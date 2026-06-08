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

from bergson.data import create_index, load_gradients
from bergson.hessians.sharded_computation import ShardedMul
from bergson.utils.logger import get_logger


@dataclass
class EkfacConfig:
    hessian_method_path: str
    gradient_path: str
    run_path: str
    debug: bool = False
    lambda_damp_factor: float = 0.1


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
            grad_buffer[:, start : start + size] = (
                v.to(device="cpu").flatten(1).numpy()
            )

        grad_buffer.flush()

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
