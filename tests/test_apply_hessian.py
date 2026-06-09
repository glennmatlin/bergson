"""Tests for the EK-FAC apply step (``bergson.hessians.apply_hessian``).

These cover the 7B-model fix: the per-document IVHP gradient is stored in the
flat (``with_structure=False``) layout instead of a single numpy *struct*
record, whose ``itemsize`` is capped at a signed C int (2**31-1 bytes) and
therefore overflows for models with more than ~0.5B tracked parameters.

The applicator runs on CPU (``world_size == 1``), so no GPU is required.
"""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from bergson.collector.collector import create_projection_matrix
from bergson.data import create_index, load_gradients
from bergson.gradients import GradientProcessor
from bergson.hessians.apply_hessian import EkfacApplicator, EkfacConfig

# Overflow threshold is sum(grad_sizes) > 2**31 / itemsize ~= 537M float32 elems.
# 24 OLMo-sized MLP modules ~= 1.08B params, comfortably past both the threshold
# and the 1B-param success criterion.
_OVERFLOW_GRAD_SIZES = {f"m{i}": 11008 * 4096 for i in range(24)}  # ~1.08B elems


def test_create_index_structured_overflows_at_7b_scale(tmp_path: Path):
    """The structured layout overflows numpy's C-int struct itemsize at 7B."""
    with pytest.raises(ValueError, match="C int"):
        create_index(
            tmp_path / "structured",
            num_grads=1,
            grad_sizes=_OVERFLOW_GRAD_SIZES,
            dtype=np.float32,
            with_structure=True,
        )


def test_create_index_flat_no_overflow_at_7b_scale(tmp_path: Path):
    """The flat layout has no such limit (64-bit array dims)."""
    buf = create_index(
        tmp_path / "flat",
        num_grads=1,
        grad_sizes=_OVERFLOW_GRAD_SIZES,
        dtype=np.float32,
        with_structure=False,
    )
    assert buf.shape == (1, sum(_OVERFLOW_GRAD_SIZES.values()))
    # A single element is writable (file is allocated, just sparse).
    buf[0, 0] = 1.0
    buf[0, -1] = 2.0
    assert buf[0, 0] == 1.0 and buf[0, -1] == 2.0


# ── End-to-end IVHP on a tiny synthetic model (CPU) ──────────────────────────


def _ref_ivhp(
    G: torch.Tensor,  # [N, O, I]
    Qa: torch.Tensor,  # [I, I]
    Qg: torch.Tensor,  # [O, O]
    lam: torch.Tensor,  # [O, I]
    damp: float,
) -> torch.Tensor:
    """Independent reference for the per-module IVHP transform.

    G' = Q_S^T @ (G @ Q_A), then divided elementwise by the damped
    eigenvalue correction. Returns the flattened [N, O*I] result.
    """
    t1 = torch.einsum("noi,ij->noj", G, Qa)  # G @ Q_A           -> [N, O, I]
    t2 = torch.einsum("nio,ob->nib", t1.transpose(1, 2), Qg)  # -> [N, I, O]
    g_prime = t2.transpose(1, 2)  # Q_S^T @ (G @ Q_A)           -> [N, O, I]
    inv = (lam + damp * lam.mean()).reciprocal()  # [O, I]
    return (g_prime * inv).reshape(G.shape[0], -1)


def _write_factors(path: Path, shapes: dict[str, tuple[int, int]], seed: int):
    """Create synthetic EK-FAC factors and a flat input gradient index."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    eigen_a, eigen_g, lam = {}, {}, {}
    grad_sizes: dict[str, int] = {}
    for name, (o, i) in shapes.items():
        # Orthogonal eigenvector matrices keep the transform well-conditioned.
        eigen_a[name] = torch.linalg.qr(torch.randn(i, i)).Q.contiguous()
        eigen_g[name] = torch.linalg.qr(torch.randn(o, o)).Q.contiguous()
        lam[name] = (torch.rand(o, i) + 0.5).contiguous()  # strictly positive
        grad_sizes[name] = o * i

    for sub, tensors in (
        ("eigen_activation_sharded", eigen_a),
        ("eigen_gradient_sharded", eigen_g),
        ("eigenvalue_correction_sharded", lam),
    ):
        (path / sub).mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path / sub / "shard_0.safetensors"))

    return eigen_a, eigen_g, lam, grad_sizes, rng


def test_apply_hessian_matches_reference_and_round_trips(tmp_path: Path):
    """Full CPU run: flat I/O, correct IVHP math, consumable output index."""
    shapes = {"layer.0": (3, 4), "layer.1": (2, 5)}  # (O, I) per module
    num_grads = 6
    factor_path = tmp_path / "kfac"
    grad_path = tmp_path / "index"
    out_path = tmp_path / "ivhp"

    eigen_a, eigen_g, lam, grad_sizes, rng = _write_factors(factor_path, shapes, seed=0)

    # Flat input gradient index (full O*I per module), filled with random grads.
    total_dim = sum(grad_sizes.values())
    in_buf = create_index(
        grad_path,
        num_grads=num_grads,
        grad_sizes=grad_sizes,
        dtype=np.float32,
        with_structure=False,
    )
    G_in = rng.standard_normal((num_grads, total_dim)).astype(np.float32)
    in_buf[:] = G_in
    in_buf.flush()

    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(grad_path),
            run_path=str(out_path),
            lambda_damp_factor=0.1,
        )
    ).compute_ivhp_sharded()

    # Output must be readable flat (how the downstream dot-score consumes it).
    out = load_gradients(out_path, structured=False)
    assert out.shape == (num_grads, total_dim)
    assert np.isfinite(out).all()
    assert np.abs(out).sum() > 0

    # Output info.json carries what get_query_grads() needs.
    with open(out_path / "info.json") as f:
        info = json.load(f)
    assert info["grad_sizes"] == grad_sizes
    assert info["dtype"]["names"] == list(grad_sizes.keys())

    # Compare each module's block against the independent reference.
    offset = 0
    for name, (o, i) in shapes.items():
        size = o * i
        g_mod = torch.from_numpy(G_in[:, offset : offset + size]).reshape(
            num_grads, o, i
        )
        expected = _ref_ivhp(g_mod, eigen_a[name], eigen_g[name], lam[name], 0.1)
        got = torch.from_numpy(out[:, offset : offset + size].copy())
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
        offset += size


def test_apply_hessian_rejects_projected_index(tmp_path: Path):
    """A projected (too-small) gradient index is rejected with a clear error."""
    shapes = {"layer.0": (3, 4)}
    factor_path = tmp_path / "kfac"
    grad_path = tmp_path / "index"
    out_path = tmp_path / "ivhp"

    _write_factors(factor_path, shapes, seed=1)

    # Build an index whose per-module size is a projected 4 (!= full 3*4=12).
    projected_sizes = {"layer.0": 4}
    buf = create_index(
        grad_path,
        num_grads=2,
        grad_sizes=projected_sizes,
        dtype=np.float32,
        with_structure=False,
    )
    buf[:] = np.ones((2, 4), dtype=np.float32)
    buf.flush()

    with pytest.raises(ValueError, match="projection"):
        EkfacApplicator(
            EkfacConfig(
                hessian_method_path=str(factor_path),
                gradient_path=str(grad_path),
                run_path=str(out_path),
            )
        ).compute_ivhp_sharded()


# ── Projected IVHP output (corpus-scale stage C) ─────────────────────────────


def _fill_full_index(grad_path: Path, grad_sizes: dict, num_grads: int, rng):
    """Allocate a flat full-dim gradient index and fill it with random values."""
    total = sum(grad_sizes.values())
    buf = create_index(
        grad_path,
        num_grads=num_grads,
        grad_sizes=grad_sizes,
        dtype=np.float32,
        with_structure=False,
    )
    data = rng.standard_normal((num_grads, total)).astype(np.float32)
    buf[:] = data
    buf.flush()
    return data


def _project_full_dim(
    full: np.ndarray,
    shapes: dict,
    p: int,
    proj_type: Literal["normal", "rademacher"] = "rademacher",
) -> np.ndarray:
    """Project a flat full-dim [N, sum(O*I)] array with bergson build's projectors."""
    cpu = torch.device("cpu")
    cols, off = [], 0
    for name, (o, i) in shapes.items():
        block = torch.from_numpy(full[:, off : off + o * i].copy()).reshape(-1, o, i)
        p_left = create_projection_matrix(
            f"{name}/left", p, o, torch.float32, cpu, proj_type
        )
        p_right = create_projection_matrix(
            f"{name}/right", p, i, torch.float32, cpu, proj_type
        )
        cols.append((p_left @ block @ p_right.T).reshape(full.shape[0], p * p).numpy())
        off += o * i
    return np.concatenate(cols, axis=1)


def test_projected_ivhp_uses_identical_build_projection(tmp_path: Path):
    """Criterion #2: apply_hessian's projection == bergson build's projection,
    applied to the same full-dim IVHP (byte-for-byte the same projectors)."""
    shapes = {"layer.0": (5, 7), "layer.1": (4, 6)}
    p, num = 3, 6
    factor_path, grad_path = tmp_path / "kfac", tmp_path / "index"
    ea, eg, lam, gs, rng = _write_factors(factor_path, shapes, seed=2)
    _fill_full_index(grad_path, gs, num, rng)

    # Full-dim IVHP, then project it externally with build's create_projection_matrix.
    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(grad_path),
            run_path=str(tmp_path / "ivhp_full"),
            lambda_damp_factor=0.1,
        )
    ).compute_ivhp_sharded()
    ivhp_full = np.asarray(
        load_gradients(tmp_path / "ivhp_full", structured=False)
    ).copy()
    expected = _project_full_dim(ivhp_full, shapes, p)

    # Projected IVHP straight from apply_hessian.
    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(grad_path),
            run_path=str(tmp_path / "ivhp_proj"),
            lambda_damp_factor=0.1,
            projection_dim=p,
        )
    ).compute_ivhp_sharded()
    got = np.asarray(load_gradients(tmp_path / "ivhp_proj", structured=False)).copy()

    assert got.shape == (num, len(shapes) * p * p)
    torch.testing.assert_close(
        torch.from_numpy(got), torch.from_numpy(expected), rtol=1e-5, atol=1e-6
    )


def test_projected_ivhp_preserves_influence_ranking(tmp_path: Path):
    """Criterion #1: projected-IVHP dot-score tracks full-dim-IVHP dot-score."""
    from scipy.stats import spearmanr

    shapes = {"m0": (64, 64), "m1": (64, 64), "m2": (64, 64)}
    p, n_q, n_t = 16, 8, 50
    factor_path, q_path = tmp_path / "kfac", tmp_path / "query_index"
    ea, eg, lam, gs, rng = _write_factors(factor_path, shapes, seed=3)
    _fill_full_index(q_path, gs, n_q, rng)

    # IVHP(query) full-dim and projected, from the same query index.
    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(q_path),
            run_path=str(tmp_path / "ivhp_full"),
            lambda_damp_factor=0.1,
        )
    ).compute_ivhp_sharded()
    ivhp_full = np.asarray(
        load_gradients(tmp_path / "ivhp_full", structured=False)
    ).copy()

    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(q_path),
            run_path=str(tmp_path / "ivhp_proj"),
            lambda_damp_factor=0.1,
            projection_dim=p,
        )
    ).compute_ivhp_sharded()
    ivhp_proj = np.asarray(
        load_gradients(tmp_path / "ivhp_proj", structured=False)
    ).copy()

    # Plant real influence structure: each train doc is a random linear
    # combination of the queries' IVHP directions plus a little noise. The true
    # influence <IVHP_q, train_t> is then dominated by the combination weights
    # (well above the JL noise floor), so there is a meaningful ranking to
    # preserve -- unlike independent random gradients, whose influence is pure
    # near-orthogonal noise that no inner-product-preserving sketch can recover.
    weights = rng.standard_normal((n_t, n_q)).astype(np.float32)
    train_full = weights @ ivhp_full
    train_full += 0.05 * rng.standard_normal(train_full.shape).astype(np.float32)
    train_proj = _project_full_dim(train_full, shapes, p)

    s_full = ivhp_full @ train_full.T  # [n_q, n_t]  true EK-FAC influence
    s_proj = ivhp_proj @ train_proj.T  # projected influence
    rho = spearmanr(s_full.flatten(), s_proj.flatten()).statistic
    assert rho > 0.9, f"projected dot-score rank corr too low: {rho:.3f}"


def test_projected_ivhp_output_dimensions(tmp_path: Path):
    """Criterion #3: per-doc output is projected-index size (p*p/module), not full."""
    p, num = 16, 2
    factor_path, grad_path = tmp_path / "kfac", tmp_path / "index"
    shapes = {"a": (40, 50), "b": (30, 60)}
    ea, eg, lam, gs, rng = _write_factors(factor_path, shapes, seed=4)
    _fill_full_index(grad_path, gs, num, rng)
    EkfacApplicator(
        EkfacConfig(
            hessian_method_path=str(factor_path),
            gradient_path=str(grad_path),
            run_path=str(tmp_path / "out"),
            lambda_damp_factor=0.1,
            projection_dim=p,
        )
    ).compute_ivhp_sharded()
    with open(tmp_path / "out" / "info.json") as f:
        info = json.load(f)
    assert all(sz == p * p for sz in info["grad_sizes"].values())
    full_per_doc = sum(o * i for o, i in shapes.values())
    proj_per_doc = len(shapes) * p * p
    assert proj_per_doc < full_per_doc  # strictly smaller than full-dim


def test_apply_hessian_output_is_self_contained_index(tmp_path: Path):
    """Both modes write an identity processor so the output loads as an index
    with zero files copied from another index (``GradientProcessor.load``
    requires ``processor_config.json``, ``normalizers.pth``, and the
    preconditioner files; downstream ``Attributor`` calls it unconditionally).
    """
    shapes = {"layer.0": (5, 7), "layer.1": (4, 6)}
    p = 3
    factor_path, grad_path = tmp_path / "kfac", tmp_path / "index"
    ea, eg, lam, gs, rng = _write_factors(factor_path, shapes, seed=6)
    _fill_full_index(grad_path, gs, 2, rng)

    for run, dim in (("full", 0), ("proj", p)):
        out_path = tmp_path / run
        EkfacApplicator(
            EkfacConfig(
                hessian_method_path=str(factor_path),
                gradient_path=str(grad_path),
                run_path=str(out_path),
                projection_dim=dim,
            )
        ).compute_ivhp_sharded()

        processor = GradientProcessor.load(out_path)
        # Identity: no normalizer/preconditioner state ever re-transforms the
        # stored IVHP gradients; the config only records the baked-in projection.
        assert not processor.normalizers
        assert not processor.preconditioners
        assert not processor.preconditioners_eigen
        assert processor.projection_dim == (p if dim else None)
        assert processor.projection_type == "rademacher"


def test_projected_ivhp_rejects_include_bias_index(tmp_path: Path):
    """A projection config built with include_bias is refused (projector mismatch)."""
    shapes = {"layer.0": (5, 7)}
    factor_path, grad_path = tmp_path / "kfac", tmp_path / "index"
    ea, eg, lam, gs, rng = _write_factors(factor_path, shapes, seed=5)
    _fill_full_index(grad_path, gs, 2, rng)

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir()
    with open(proc_dir / "processor_config.json", "w") as f:
        json.dump(
            {
                "projection_dim": 3,
                "projection_type": "rademacher",
                "include_bias": True,
                "reshape_to_square": False,
            },
            f,
        )
    with pytest.raises(ValueError, match="include_bias"):
        EkfacApplicator(
            EkfacConfig(
                hessian_method_path=str(factor_path),
                gradient_path=str(grad_path),
                run_path=str(tmp_path / "out"),
                projection_config_path=str(proc_dir),
            )
        ).compute_ivhp_sharded()
