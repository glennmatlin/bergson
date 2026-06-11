import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch import Tensor

from bergson.collector.collector import create_projection_matrix
from bergson.data import create_index, load_gradients
from bergson.gradients import GradientProcessor
from bergson.hessians.sharded_computation import ShardedMul
from bergson.utils.logger import get_logger


@dataclass
class EkfacConfig:
    hessian_method_path: str
    gradient_path: str
    run_path: str
    debug: bool = False
    lambda_damp_factor: float = 0.1

    projection_dim: int = 0
    """Project the IVHP output into a ``projection_dim``-square space per module
    (matching a ``bergson build --projection_dim N`` index) so it can be
    dot-scored against a projected corpus. ``0`` keeps the full-dimensional
    output (the default; unchanged for existing users)."""

    projection_type: str = "rademacher"
    """Random-projection family, must match the train index
    (``bergson build`` default is ``rademacher``). Ignored unless projecting."""

    projection_config_path: str = ""
    """Optional path to a built index directory; its ``processor_config.json``
    is the source of truth for ``projection_dim``/``projection_type`` (and is
    checked for unsupported ``include_bias``/``reshape_to_square``). Overrides
    the ``projection_dim``/``projection_type`` fields above when set."""

    ivhp_doc_batch: int = 0
    """Number of documents processed at once when projecting (fused path).
    ``0`` auto-sizes the batch to keep one module's transient full-dim IVHP
    near ~1 GB. Has no effect on the numerical result, only on peak memory."""


class EkfacApplicator:
    def __init__(self, cfg: EkfacConfig):
        self.cfg = cfg
        self.path = cfg.hessian_method_path
        self.gradient_path = cfg.gradient_path

        self.logger = get_logger(
            "EkfacApplicator", level="DEBUG" if cfg.debug else "INFO"
        )

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.device = f"cuda:{self.rank}" if torch.cuda.is_available() else "cpu"

        self.sharded_computer = ShardedMul()

    def compute_ivhp_sharded(self):
        eigen_a = load_file(
            self.path + f"/eigen_activation_sharded/shard_{self.rank}.safetensors",
            device=self.device,
        )
        eigen_g = load_file(
            self.path + f"/eigen_gradient_sharded/shard_{self.rank}.safetensors",
            device=self.device,
        )
        lambda_factor = load_file(
            self.path + f"/eigenvalue_correction_sharded/shard_{self.rank}.safetensors",
            device=self.device,
        )

        for k, v in lambda_factor.items():
            eigen_a[k] = eigen_a[k].to(dtype=torch.float32)
            eigen_g[k] = eigen_g[k].to(dtype=torch.float32)
            lambda_factor[k] = v.to(dtype=torch.float32)

        # The IVHP output is a full-dimensional (O*I per module) per-document
        # gradient. We store it in the flat ``(num_grads, total_dim)`` layout
        # rather than as a numpy *struct* record: a structured dtype caps its
        # ``itemsize`` at a signed C int (2**31-1 bytes), so a single record
        # holding every module's full gradient overflows for models with more
        # than ~0.5B tracked params (e.g. OLMo-3-7B). The flat layout uses
        # 64-bit array dimensions and is byte-identical to the structured one.
        grad_sizes = {
            name: eigen_g[name].shape[1] * eigen_a[name].shape[1] for name in eigen_a
        }

        with open(os.path.join(self.gradient_path, "info.json")) as f:
            info = json.load(f)

        # Read the input gradient index flat as well (loading it structured would
        # hit the same C-int overflow at 7B). Per-module column slices are taken
        # by name from the index's own ``grad_sizes`` order, exactly mirroring
        # structured field access.
        mmap = load_gradients(self.gradient_path, structured=False)
        needs_cast = not np.issubdtype(mmap.dtype, np.floating)
        input_offsets = self._column_offsets(info["grad_sizes"])

        # Projected mode: fuse the projection into the IVHP so the full-dim output
        # is never stored. Handled separately to keep the full-dim path below
        # byte-for-byte unchanged.
        projection = self._resolve_projection()
        if projection is not None:
            self._compute_projected(
                eigen_a,
                eigen_g,
                lambda_factor,
                info,
                mmap,
                needs_cast,
                input_offsets,
                projection,
            )
            return

        grad_buffer = create_index(
            Path(self.cfg.run_path),
            num_grads=info["num_grads"],
            grad_sizes=grad_sizes,
            dtype=np.float32,
            with_structure=False,
        )
        output_offsets = self._column_offsets(grad_sizes)

        self.logger.info(
            f"Loaded gradients for {info['num_grads']} queries and computing IVHP..."
        )

        transformed_gradients: dict[str, Tensor] = {}
        for k, v in eigen_a.items():
            o_dim, i_dim = eigen_g[k].shape[1], eigen_a[k].shape[1]
            if k not in input_offsets:
                raise KeyError(
                    f"Module '{k}' has EK-FAC factors but is absent from the "
                    f"gradient index at {self.gradient_path}."
                )
            start, size = input_offsets[k]
            if size != o_dim * i_dim:
                raise ValueError(
                    f"Gradient index module '{k}' stores {size} values per "
                    f"document but the EK-FAC factors require the full "
                    f"{o_dim}x{i_dim}={o_dim * i_dim}. apply_hessian needs a "
                    "full-dimensional gradient index (build with "
                    "--projection_dim 0), not a projected one."
                )
            sliced = mmap[:, start : start + size]
            if needs_cast:
                sliced = sliced.astype(np.float32)
            gradients_noi = torch.from_numpy(np.ascontiguousarray(sliced)).to(
                device=self.device, dtype=torch.float32
            )
            gradients_noi = gradients_noi.view(-1, o_dim, i_dim)
            transformed_gradients[k] = self.sharded_computer._matmul(
                vector_nsa=gradients_noi, matrix_cb=v
            )

        self.logger.debug("Finished G @ Q_A")
        del eigen_a
        gc.collect()

        for k, v in eigen_g.items():
            transformed_gradients[k] = self.sharded_computer._matmul(
                vector_nsa=transformed_gradients[k].transpose(-2, -1), matrix_cb=v
            ).transpose(-2, -1)

        self.logger.debug("Finished G'=Q_S.T @ G @ Q_A")
        del eigen_g
        gc.collect()

        for k, v in lambda_factor.items():
            self.sharded_computer._hadamard(
                matrix_noi=transformed_gradients[k],
                lambda_ci=v,
                lambda_damp_factor=self.cfg.lambda_damp_factor,
            )

        self.logger.debug("Finished G'/lambda")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for k, v in transformed_gradients.items():
            start, size = output_offsets[k]
            grad_buffer[:, start : start + size] = v.to(device="cpu").flatten(1).numpy()

        grad_buffer.flush()
        self._save_identity_processor(projection=None)

        self.logger.info(f"Saved IVHP gradients to {self.cfg.run_path}")

    @staticmethod
    def _column_offsets(grad_sizes: dict[str, int]) -> dict[str, tuple[int, int]]:
        """Map each module to its ``(start, size)`` column span in a flat index."""
        offsets: dict[str, tuple[int, int]] = {}
        start = 0
        for name, size in grad_sizes.items():
            offsets[name] = (start, size)
            start += size
        return offsets

    def _save_identity_processor(self, projection: dict | None) -> None:
        """Write an identity ``GradientProcessor`` next to the IVHP gradients so
        the output is a self-contained, loadable index (``GradientProcessor.load``
        requires ``processor_config.json``, ``normalizers.pth``, and the
        preconditioner files). The stored gradients are already fully
        transformed, so no normalizer or preconditioner state applies; the
        config records only the projection baked into them.
        """
        if self.rank != 0:
            return
        GradientProcessor(
            projection_dim=projection["dim"] if projection else None,
            projection_type=projection["type"] if projection else "rademacher",
        ).save(Path(self.cfg.run_path))

    def _resolve_projection(self) -> dict | None:
        """Resolve the projection settings (or ``None`` for full-dim output).

        When ``projection_config_path`` is set, the train index's
        ``processor_config.json`` is the source of truth — this is how we reuse
        the *identical* projection ``bergson build`` applied to the corpus.
        """
        cfg = self.cfg
        if cfg.projection_config_path:
            with open(
                os.path.join(cfg.projection_config_path, "processor_config.json")
            ) as f:
                pc = json.load(f)
            dim = pc.get("projection_dim") or 0
            ptype = pc.get("projection_type", "rademacher")
            include_bias = pc.get("include_bias", False)
            reshape = pc.get("reshape_to_square", False)
        else:
            dim = cfg.projection_dim
            ptype = cfg.projection_type
            include_bias = False
            reshape = False

        if not dim:
            return None

        if include_bias:
            raise ValueError(
                "Projected IVHP does not support an index built with "
                "include_bias=True: the bias column changes the right projector's "
                "shape, so the IVHP and train projections would differ and the "
                "dot-scores would be meaningless."
            )
        if reshape:
            raise ValueError(
                "Projected IVHP does not support reshape_to_square=True indices."
            )
        if ptype not in ("normal", "rademacher"):
            raise ValueError(f"Unknown projection_type: {ptype!r}")

        return {"dim": int(dim), "type": ptype}

    def _compute_projected(
        self,
        eigen_a: dict[str, Tensor],
        eigen_g: dict[str, Tensor],
        lambda_factor: dict[str, Tensor],
        info: dict,
        mmap: np.ndarray,
        needs_cast: bool,
        input_offsets: dict[str, tuple[int, int]],
        projection: dict,
    ) -> None:
        """Fused project-after-IVHP: compute each module's full-dim IVHP in
        memory, project it with the *same* factored projector ``bergson build``
        used (``P_left @ IVHP @ P_right.T``), and store only the ``p*p`` result.

        The full-dim IVHP is never materialized on disk, keeping per-document
        output at projected-index scale (``p*p`` per module).
        """
        p = projection["dim"]
        ptype = projection["type"]
        num_grads = int(info["num_grads"])
        device = torch.device(self.device)

        out_grad_sizes = {name: p * p for name in eigen_a}
        grad_buffer = create_index(
            Path(self.cfg.run_path),
            num_grads=num_grads,
            grad_sizes=out_grad_sizes,
            dtype=np.float32,
            with_structure=False,
        )
        output_offsets = self._column_offsets(out_grad_sizes)

        # Reuse bergson build's exact factored projectors (same md5(name/side)
        # seed, same projection_type) so the IVHP lands in the corpus subspace.
        projectors: dict[str, tuple[Tensor, Tensor, int, int, int, int]] = {}
        max_grad_dim = 1
        for name in eigen_a:
            o_dim, i_dim = eigen_g[name].shape[1], eigen_a[name].shape[1]
            if name not in input_offsets:
                raise KeyError(
                    f"Module '{name}' has EK-FAC factors but is absent from the "
                    f"gradient index at {self.gradient_path}."
                )
            start, size = input_offsets[name]
            if size != o_dim * i_dim:
                raise ValueError(
                    f"Gradient index module '{name}' stores {size} values per "
                    f"document but the EK-FAC factors require the full "
                    f"{o_dim}x{i_dim}={o_dim * i_dim}. apply_hessian needs a "
                    "full-dimensional gradient index (build with "
                    "--projection_dim 0), not a projected one."
                )
            p_left = create_projection_matrix(
                f"{name}/left", p, o_dim, torch.float32, device, ptype
            )
            p_right = create_projection_matrix(
                f"{name}/right", p, i_dim, torch.float32, device, ptype
            )
            projectors[name] = (p_left, p_right, start, size, o_dim, i_dim)
            max_grad_dim = max(max_grad_dim, o_dim * i_dim)

        # Auto-size the document batch to keep one module's transient full-dim
        # IVHP near ~1 GB (fp32). Batching is numerically transparent: the IVHP
        # is independent per document.
        batch = self.cfg.ivhp_doc_batch or max(1, 1_000_000_000 // (max_grad_dim * 4))

        self.logger.info(
            f"Computing projected (dim={p}) IVHP for {num_grads} queries "
            f"in batches of {batch}..."
        )

        for b0 in range(0, num_grads, batch):
            rows = slice(b0, min(b0 + batch, num_grads))
            for name, (
                p_left,
                p_right,
                start,
                size,
                o_dim,
                i_dim,
            ) in projectors.items():
                sliced = mmap[rows, start : start + size]
                if needs_cast:
                    sliced = sliced.astype(np.float32)
                g = (
                    torch.from_numpy(np.ascontiguousarray(sliced))
                    .to(device=device, dtype=torch.float32)
                    .view(-1, o_dim, i_dim)
                )
                # IVHP: G' = Q_S^T @ (G @ Q_A), then / damped lambda (same ops as
                # the full-dim path, one module at a time).
                t = self.sharded_computer._matmul(vector_nsa=g, matrix_cb=eigen_a[name])
                t = self.sharded_computer._matmul(
                    vector_nsa=t.transpose(-2, -1), matrix_cb=eigen_g[name]
                ).transpose(-2, -1)
                self.sharded_computer._hadamard(
                    matrix_noi=t,
                    lambda_ci=lambda_factor[name],
                    lambda_damp_factor=self.cfg.lambda_damp_factor,
                )
                # Factored projection: P_left @ IVHP @ P_right.T -> [b, p, p].
                projected = (p_left @ t @ p_right.T).flatten(1)
                out_start, out_size = output_offsets[name]
                grad_buffer[rows, out_start : out_start + out_size] = projected.to(
                    device="cpu"
                ).numpy()
                del g, t, projected

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        grad_buffer.flush()
        self._save_identity_processor(projection)
        self.logger.info(
            f"Saved projected (dim={p}) IVHP gradients to {self.cfg.run_path}"
        )


if __name__ == "__main__":
    from datetime import timedelta

    from simple_parsing import ArgumentParser

    parser = ArgumentParser()
    parser.add_arguments(EkfacConfig, dest="cfg")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if world_size > 1:
        addr = os.environ.get("MASTER_ADDR", "localhost")
        port = os.environ.get("MASTER_PORT", "29500")

        dist.init_process_group(
            "nccl",
            init_method=f"tcp://{addr}:{port}",
            device_id=torch.device(f"cuda:{local_rank}"),
            rank=rank,
            timeout=timedelta(hours=1),
            world_size=world_size,
        )

    applicator = EkfacApplicator(args.cfg)
    applicator.compute_ivhp_sharded()

    if dist.is_initialized():
        dist.destroy_process_group()
