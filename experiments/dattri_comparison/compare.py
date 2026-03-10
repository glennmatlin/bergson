"""Shared utilities for bergson vs dattri gradient inner product comparison.

Collects per-sample gradients from both libraries, computes score matrices
(G @ G.T), and reports agreement metrics (correlation, rank overlap, etc.).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from scipy import stats as scipy_stats
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel

from bergson.collector.collector import CollectorComputer, HookCollectorBase
from bergson.collector.in_memory_collector import InMemoryCollector
from bergson.config import DataConfig, IndexConfig
from bergson.data import allocate_batches
from bergson.gradients import GradientProcessor


def setup_deterministic_attention(force_math: bool = True):
    """Control the SDPA backend for attention computation.

    When ``force_math=True`` (default), disables Flash and efficient SDPA
    backends so both bergson and dattri use the math backend.  Without this,
    bergson (direct ``model(x)``) uses Flash/efficient attention, while
    dattri (``functional_call`` inside ``vmap(grad(...))``) falls back to
    the math backend.  The different backends produce numerically different
    results, causing gradient mismatches.

    When ``force_math=False``, re-enables PyTorch's default SDPA backend
    selection (Flash/efficient when available).
    """
    torch.backends.cuda.enable_flash_sdp(not force_math)
    torch.backends.cuda.enable_mem_efficient_sdp(not force_math)


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------


def prepare_dataset(
    dataset_name: str,
    tokenizer_name: str,
    n_samples: int,
    max_length: int,
    split: str = "train",
    text_column: str = "text",
) -> Dataset:
    """Tokenize and truncate a HF dataset for both bergson and dattri.

    Returns a Dataset with ``input_ids`` (list[int]) and ``length`` (int) columns.
    Every sequence is exactly ``max_length`` tokens (truncated or padded).
    """
    from datasets import load_dataset

    raw = load_dataset(dataset_name, split=split)
    raw = raw.select(range(min(n_samples * 2, len(raw))))  # take more to allow for short docs

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(examples):
        out = tokenizer(
            examples[text_column],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_attention_mask=False,
        )
        out["length"] = [max_length] * len(out["input_ids"])
        return out

    ds = raw.map(tokenize_fn, batched=True, remove_columns=raw.column_names)
    ds = ds.select(range(min(n_samples, len(ds))))
    return ds


# ---------------------------------------------------------------------------
# Layer name discovery
# ---------------------------------------------------------------------------


def get_linear_layer_names(model: nn.Module) -> list[str]:
    """Return names of nn.Linear modules (matching bergson's LayerAdapter)."""
    names = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            names.append(name)
    return names


def bergson_to_param_names(
    bergson_names: list[str], model: PreTrainedModel
) -> list[str]:
    """Convert bergson module names (relative to base_model) to full parameter names.

    bergson discovers modules on model.base_model, giving names like
    'layers.0.attention.query_key_value'. dattri needs full parameter names
    like 'gpt_neox.layers.0.attention.query_key_value.weight'.

    This function finds the prefix by matching base_model's modules against
    the full model's state_dict keys.
    """
    state_dict_keys = set(model.state_dict().keys())

    # Try with just .weight suffix first (no prefix needed)
    test_name = f"{bergson_names[0]}.weight"
    if test_name in state_dict_keys:
        return [f"{n}.weight" for n in bergson_names]

    # Find the prefix by looking at all state_dict keys
    for key in state_dict_keys:
        if key.endswith(f"{bergson_names[0]}.weight"):
            prefix = key[: -len(f"{bergson_names[0]}.weight")]
            return [f"{prefix}{n}.weight" for n in bergson_names]

    raise ValueError(
        f"Cannot find parameter prefix. bergson name '{bergson_names[0]}' "
        f"not found in state_dict keys."
    )


def filter_layer_names(all_names: list[str], pattern: str | None) -> list[str]:
    """Apply a glob-based exclusion pattern (same as bergson's filter_modules)."""
    if pattern is None:
        return all_names
    from fnmatch import fnmatchcase

    return [n for n in all_names if not fnmatchcase(n, pattern)]


# ---------------------------------------------------------------------------
# Bergson gradient collection
# ---------------------------------------------------------------------------


@dataclass
class BergsonResult:
    scores: torch.Tensor  # [N, N]
    grad_dict: dict[str, torch.Tensor]  # {module_name: [N, grad_dim]}
    module_names: list[str]


def collect_bergson_scores(
    model: PreTrainedModel,
    dataset: Dataset,
    output_path: Path,
    max_length: int,
    filter_modules_pattern: str | None = None,
    target_modules: set[str] | None = None,
) -> BergsonResult:
    """Collect per-sample gradients via bergson and compute G @ G.T."""
    output_path.mkdir(parents=True, exist_ok=True)
    # CollectorComputer saves total_processed.pt to partial_run_path
    partial_path = Path(str(output_path) + ".part")
    partial_path.mkdir(parents=True, exist_ok=True)

    index_cfg = IndexConfig(
        run_path=str(output_path),
        model="dummy",  # not used for loading; model already loaded
        projection_dim=0,  # disable projection
        skip_preconditioners=True,
        normalizer="none",
        precision="fp32",
        loss_fn="ce",
        loss_reduction="mean",
        label_smoothing=0.0,
        token_batch_size=max_length,
        filter_modules=filter_modules_pattern,
    )

    processor = GradientProcessor(projection_dim=None)

    collector = InMemoryCollector(
        model=model.base_model,
        processor=processor,
        data=dataset,
        cfg=index_cfg,
        target_modules=target_modules,
    )

    batches = allocate_batches(dataset["length"], max_length)
    computer = CollectorComputer(
        model=model,
        data=dataset,
        collector=collector,
        batches=batches,
        cfg=index_cfg,
    )

    print("  [bergson] Collecting gradients...")
    computer.run_with_collector_hooks(desc="bergson gradients")

    grad_dict = collector.gradients
    module_names = list(grad_dict.keys())

    # Concatenate all module gradients: [N, total_grad_dim]
    all_grads = torch.cat(
        [grad_dict[m].flatten(1).float() for m in module_names], dim=1
    )
    print(f"  [bergson] Gradient shape: {all_grads.shape}")

    # Compute score matrix on GPU
    all_grads_gpu = all_grads.cuda()
    scores = all_grads_gpu @ all_grads_gpu.T
    scores = scores.cpu()

    return BergsonResult(scores=scores, grad_dict=grad_dict, module_names=module_names)


# ---------------------------------------------------------------------------
# Dattri gradient collection
# ---------------------------------------------------------------------------


@dataclass
class DattriResult:
    scores: torch.Tensor  # [N, N]
    grad_tensor: torch.Tensor  # [N, total_grad_dim]


def collect_dattri_scores(
    model: PreTrainedModel,
    dataset: Dataset,
    layer_names: list[str],
    max_length: int,
    dattri_batch_size: int | None = None,
) -> DattriResult:
    """Collect per-sample gradients via dattri and compute G @ G.T.

    Instead of using dattri's ``layer_name`` parameter (which wraps the loss
    function with ``partial_param`` and can produce incorrect gradients), we
    control which parameters are differentiated by setting ``requires_grad``
    only on the target parameters.  ``functional_call`` with a partial param
    dict uses the model's own weights for the remaining parameters.
    """
    from dattri.algorithm.base import BaseInnerProductAttributor
    from dattri.task import AttributionTask

    model_device = next(model.parameters()).device

    def loss_func(params, data_target_pair):
        x, y = data_target_pair
        x = x.to(model_device)
        y = y.to(model_device)
        output = torch.func.functional_call(model, params, (x,))
        logits = output.logits[:, :-1].contiguous()
        labels = y[:, 1:].contiguous()
        loss = nn.CrossEntropyLoss(ignore_index=-100)(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )
        return loss

    # Map bergson layer names to full parameter names for dattri
    dattri_layer_names = bergson_to_param_names(layer_names, model)
    target_param_set = set(dattri_layer_names)
    print(f"  [dattri] Target layers ({len(dattri_layer_names)}): {dattri_layer_names[:3]}")

    # Set requires_grad=True ONLY on target parameters so that dattri's
    # flatten_func / vmap(grad(...)) only differentiates w.r.t. them.
    orig_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    model.requires_grad_(False)
    for name, param in model.named_parameters():
        if name in target_param_set:
            param.requires_grad_(True)

    task = AttributionTask(
        loss_func=loss_func,
        model=model,
        checkpoints=model.state_dict(),
    )

    # No layer_name — we control param selection via requires_grad
    attributor = BaseInnerProductAttributor(
        task=task,
        device="cuda",
    )

    # Build a DataLoader that returns (input_ids, labels) tuples
    dataset.set_format(type="torch", columns=["input_ids"])

    def collate_fn(batch):
        input_ids = torch.stack([item["input_ids"] for item in batch])
        labels = input_ids.clone()
        return (input_ids, labels)

    bs = dattri_batch_size or len(dataset)
    loader = DataLoader(dataset, batch_size=bs, collate_fn=collate_fn)

    # Extract raw per-sample gradients via generate_train_rep
    print("  [dattri] Computing per-sample gradients...")
    all_grads = []
    for batch_data in loader:
        # generate_train_rep expects shape (1, batch_size, ...)
        batch_data_device = tuple(d.to("cuda").unsqueeze(0) for d in batch_data)
        batch_grads = attributor.generate_train_rep(ckpt_idx=0, data=batch_data_device)
        all_grads.append(batch_grads.detach().cpu())
    grad_tensor = torch.cat(all_grads, dim=0).float()
    print(f"  [dattri] Gradient shape: {grad_tensor.shape}")

    # Compute score matrix from gradients
    grad_gpu = grad_tensor.cuda()
    scores = (grad_gpu @ grad_gpu.T).cpu().float()

    # Restore original requires_grad state
    for n, p in model.named_parameters():
        p.requires_grad_(orig_requires_grad[n])

    return DattriResult(scores=scores, grad_tensor=grad_tensor)


# ---------------------------------------------------------------------------
# Comparison metrics
# ---------------------------------------------------------------------------


def compare_scores(
    bergson_scores: torch.Tensor,
    dattri_scores: torch.Tensor,
) -> dict:
    """Compute agreement metrics between bergson and dattri score matrices."""
    b = bergson_scores.detach().float().numpy()
    d = dattri_scores.detach().float().numpy()

    n = b.shape[0]
    assert b.shape == d.shape == (n, n), f"Shape mismatch: {b.shape} vs {d.shape}"

    metrics: dict = {}

    # --- Scale comparison ---
    metrics["bergson_mean"] = float(np.mean(b))
    metrics["bergson_std"] = float(np.std(b))
    metrics["dattri_mean"] = float(np.mean(d))
    metrics["dattri_std"] = float(np.std(d))
    metrics["mean_ratio"] = float(np.mean(b) / (np.mean(d) + 1e-30))
    metrics["std_ratio"] = float(np.std(b) / (np.std(d) + 1e-30))

    # Linear regression: bergson ~ slope * dattri + intercept
    b_flat = b.ravel()
    d_flat = d.ravel()
    slope, intercept, r_value, _, _ = scipy_stats.linregress(d_flat, b_flat)
    metrics["linreg_slope"] = float(slope)
    metrics["linreg_intercept"] = float(intercept)
    metrics["linreg_r_squared"] = float(r_value**2)

    # --- Elementwise agreement ---
    abs_errors = np.abs(b - d)
    metrics["max_abs_error"] = float(np.max(abs_errors))
    metrics["mean_abs_error"] = float(np.mean(abs_errors))
    metrics["median_abs_error"] = float(np.median(abs_errors))

    denom = np.maximum(np.abs(d), 1e-8)
    metrics["mean_relative_error"] = float(np.mean(abs_errors / denom))

    # Pearson correlation (flattened)
    pearson_r, _ = scipy_stats.pearsonr(b_flat, d_flat)
    metrics["pearson_r"] = float(pearson_r)

    # --- Rank agreement ---
    spearman_rhos = []
    top5_overlaps = []
    top10_overlaps = []
    top20_overlaps = []
    argmax_matches = 0

    for i in range(n):
        rho, _ = scipy_stats.spearmanr(b[i], d[i])
        spearman_rhos.append(rho)

        b_rank = np.argsort(-b[i])
        d_rank = np.argsort(-d[i])

        if b_rank[0] == d_rank[0]:
            argmax_matches += 1

        for k, overlaps in [(5, top5_overlaps), (10, top10_overlaps), (20, top20_overlaps)]:
            k_actual = min(k, n)
            b_topk = set(b_rank[:k_actual])
            d_topk = set(d_rank[:k_actual])
            overlaps.append(len(b_topk & d_topk) / k_actual)

    metrics["mean_spearman_rho"] = float(np.mean(spearman_rhos))
    metrics["min_spearman_rho"] = float(np.min(spearman_rhos))
    metrics["top5_overlap"] = float(np.mean(top5_overlaps))
    metrics["top10_overlap"] = float(np.mean(top10_overlaps))
    metrics["top20_overlap"] = float(np.mean(top20_overlaps))
    metrics["argmax_agreement"] = float(argmax_matches / n)

    return metrics


def compare_gradients(
    bergson_grads: torch.Tensor,
    dattri_grads: torch.Tensor,
    sample_idx: int = 0,
) -> dict:
    """Compare raw gradient vectors for a single sample (sanity check)."""
    b = bergson_grads[sample_idx].detach().float()
    d = dattri_grads[sample_idx].detach().float()

    # Truncate to matching length if needed (layer subsets may differ slightly)
    min_len = min(len(b), len(d))
    b = b[:min_len]
    d = d[:min_len]

    cos_sim = float(torch.nn.functional.cosine_similarity(b.unsqueeze(0), d.unsqueeze(0)).item())
    pearson_r = float(scipy_stats.pearsonr(b.numpy(), d.numpy())[0])
    abs_diff = (b - d).abs()

    return {
        "sample_idx": sample_idx,
        "grad_dim": min_len,
        "cosine_similarity": cos_sim,
        "pearson_r": pearson_r,
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "bergson_norm": float(b.norm()),
        "dattri_norm": float(d.norm()),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_metrics(metrics: dict, title: str = "Score Comparison") -> None:
    """Pretty-print comparison metrics."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")

    print("\n  Scale comparison:")
    print(f"    bergson  mean={metrics['bergson_mean']:.6e}  std={metrics['bergson_std']:.6e}")
    print(f"    dattri   mean={metrics['dattri_mean']:.6e}  std={metrics['dattri_std']:.6e}")
    print(f"    mean ratio: {metrics['mean_ratio']:.6f}")
    print(f"    std ratio:  {metrics['std_ratio']:.6f}")
    print(f"    linreg slope={metrics['linreg_slope']:.6f}  intercept={metrics['linreg_intercept']:.6e}  R^2={metrics['linreg_r_squared']:.6f}")

    print("\n  Elementwise agreement:")
    print(f"    max abs error:    {metrics['max_abs_error']:.6e}")
    print(f"    mean abs error:   {metrics['mean_abs_error']:.6e}")
    print(f"    median abs error: {metrics['median_abs_error']:.6e}")
    print(f"    mean relative error: {metrics['mean_relative_error']:.6e}")
    print(f"    Pearson r: {metrics['pearson_r']:.6f}")

    print("\n  Rank agreement:")
    print(f"    mean Spearman rho: {metrics['mean_spearman_rho']:.6f}")
    print(f"    min Spearman rho:  {metrics['min_spearman_rho']:.6f}")
    print(f"    top-5 overlap:  {metrics['top5_overlap']:.4f}")
    print(f"    top-10 overlap: {metrics['top10_overlap']:.4f}")
    print(f"    top-20 overlap: {metrics['top20_overlap']:.4f}")
    print(f"    argmax agreement: {metrics['argmax_agreement']:.4f}")

    # Pass/fail summary
    pearson_ok = metrics["pearson_r"] > 0.999
    spearman_ok = metrics["mean_spearman_rho"] > 0.99
    top5_ok = metrics["top5_overlap"] > 0.90

    status = "PASS" if (pearson_ok and spearman_ok and top5_ok) else "FAIL"
    print(f"\n  Status: {status}")
    if not pearson_ok:
        print(f"    FAIL: Pearson r = {metrics['pearson_r']:.6f} (need > 0.999)")
    if not spearman_ok:
        print(f"    FAIL: Spearman rho = {metrics['mean_spearman_rho']:.6f} (need > 0.99)")
    if not top5_ok:
        print(f"    FAIL: top-5 overlap = {metrics['top5_overlap']:.4f} (need > 0.90)")

    print(f"{'=' * 60}\n")
    return status == "PASS"


def save_results(results: dict, output_path: Path) -> None:
    """Save results to JSON."""
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to {output_path / 'results.json'}")
