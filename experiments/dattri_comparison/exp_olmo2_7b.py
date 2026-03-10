"""Experiment 5: OLMo-2-7B-Instruct + Pile-10k — raw gradient inner product comparison.

Uses a single transformer layer subset to keep memory manageable.
Note: OLMo 3 requires transformers >= 4.57.0 but bergson pins < 4.56.0,
so we use OLMo 2 instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.dattri_comparison.compare import (
    BergsonResult,
    DattriResult,
    collect_bergson_scores,
    collect_dattri_scores,
    compare_gradients,
    compare_scores,
    get_linear_layer_names,
    prepare_dataset,
    print_metrics,
    save_results,
    setup_deterministic_attention,
)

MODEL_NAME = "allenai/OLMo-2-1124-7B-Instruct"
DATASET_NAME = "NeelNanda/pile-10k"
N_SAMPLES = 20
MAX_LENGTH = 128
OUTPUT_DIR = Path("runs/dattri_comparison/olmo2_7b")

# Use middle layer (layer 16 of 32) for representative gradients
LAYER_INDICES = [16]


def get_layer_subset_names(model, layer_indices: list[int]) -> tuple[list[str], set[str]]:
    """Get linear layer names for a subset of transformer layers."""
    all_names = get_linear_layer_names(model.base_model)

    selected = []
    for name in all_names:
        for idx in layer_indices:
            if (
                name.startswith(f"layers.{idx}.")
                or f".layers.{idx}." in name
            ):
                selected.append(name)
                break

    return selected, set(selected)


def run(
    force_math_sdpa: bool = True,
    output_dir: Path | None = None,
) -> bool:
    setup_deterministic_attention(force_math_sdpa)
    out = output_dir or OUTPUT_DIR

    sdpa_mode = "math" if force_math_sdpa else "default"
    print(f"\n{'#' * 60}")
    print(f"  Experiment 5: {MODEL_NAME}")
    print(f"  N={N_SAMPLES}, max_length={MAX_LENGTH}, SDPA={sdpa_mode}")
    print(f"  Layer subset: indices {LAYER_INDICES}")
    print(f"{'#' * 60}\n")

    # Load model in fp32
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32, device_map="cuda"
    )
    model.requires_grad_(False)
    model.get_input_embeddings().requires_grad_(True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Total model parameters: {n_params:,}")

    # Find layer subset
    layer_names, target_modules = get_layer_subset_names(model, LAYER_INDICES)
    if not layer_names:
        all_names = get_linear_layer_names(model.base_model)
        print(f"  All linear layers ({len(all_names)}):")
        for n in all_names[:10]:
            print(f"    {n}")
        raise RuntimeError("Could not find layer subset")

    subset_params = sum(
        p.numel() for n, p in model.base_model.named_parameters()
        if any(ln in n for ln in layer_names)
    )
    print(f"  Layer subset: {len(layer_names)} linear layers, ~{subset_params:,} params")
    for name in layer_names:
        print(f"    {name}")

    # Prepare dataset
    print("Preparing dataset...")
    dataset = prepare_dataset(
        dataset_name=DATASET_NAME,
        tokenizer_name=MODEL_NAME,
        n_samples=N_SAMPLES,
        max_length=MAX_LENGTH,
    )
    print(f"  Dataset: {len(dataset)} samples, {MAX_LENGTH} tokens each")

    # Collect bergson scores
    bergson_result: BergsonResult = collect_bergson_scores(
        model=model,
        dataset=dataset,
        output_path=out / "bergson",
        max_length=MAX_LENGTH,
        target_modules=target_modules,
    )

    # Collect dattri scores (small batch size for 7B vmap memory)
    dattri_result: DattriResult = collect_dattri_scores(
        model=model,
        dataset=dataset,
        layer_names=layer_names,
        max_length=MAX_LENGTH,
        dattri_batch_size=2,
    )

    # Sanity check
    print("\n--- Gradient vector sanity check (sample 0) ---")
    bergson_flat = torch.cat(
        [bergson_result.grad_dict[m].flatten(1).float() for m in bergson_result.module_names],
        dim=1,
    )
    grad_check = compare_gradients(bergson_flat, dattri_result.grad_tensor, sample_idx=0)
    for k, v in grad_check.items():
        print(f"  {k}: {v}")

    # Compare score matrices
    metrics = compare_scores(bergson_result.scores, dattri_result.scores)
    passed = print_metrics(metrics, title="OLMo-2-7B Score Comparison")

    all_results = {
        "experiment": "olmo2_7b",
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "n_samples": N_SAMPLES,
        "max_length": MAX_LENGTH,
        "layer_indices": LAYER_INDICES,
        "n_subset_layers": len(layer_names),
        "gradient_sanity_check": grad_check,
        "score_metrics": metrics,
        "passed": passed,
    }
    save_results(all_results, out)

    return passed


if __name__ == "__main__":
    passed = run()
    sys.exit(0 if passed else 1)
