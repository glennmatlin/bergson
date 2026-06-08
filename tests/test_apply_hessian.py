"""Tests for the EK-FAC apply step (``bergson.hessians.apply_hessian``).

These cover the 7B-model fix: the per-document IVHP gradient is stored in the
flat (``with_structure=False``) layout instead of a single numpy *struct*
record, whose ``itemsize`` is capped at a signed C int (2**31-1 bytes) and
therefore overflows for models with more than ~0.5B tracked parameters.

The applicator runs on CPU (``world_size == 1``), so no GPU is required.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from bergson.data import create_index, load_gradients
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

    eigen_a, eigen_g, lam, grad_sizes, rng = _write_factors(
        factor_path, shapes, seed=0
    )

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
