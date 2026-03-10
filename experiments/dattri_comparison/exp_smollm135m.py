"""Experiment 3: SmolLM-135M + TinyStories — raw gradient inner product comparison.

Uses a layer subset to keep memory manageable (~135M params total,
but we only collect gradients from 3 transformer layers).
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

MODEL_NAME = "HuggingFaceTB/SmolLM-135M"
DATASET_NAME = "roneneldan/TinyStories"
N_SAMPLES = 50
MAX_LENGTH = 128
OUTPUT_DIR = Path("runs/dattri_comparison/smollm135m")

# Select layers 0, 14, 29 (first, middle, last) for tractable memory
LAYER_INDICES = [0, 14, 29]


def get_layer_subset_names(model, layer_indices: list[int]) -> tuple[list[str], set[str]]:
    """Get linear layer names for a subset of transformer layers.

    Returns (dattri_layer_names, bergson_target_modules).
    """
    all_names = get_linear_layer_names(model.base_model)

    # Figure out the naming convention (layers.X.* for LLaMA-style)
    selected = []
    for name in all_names:
        for idx in layer_indices:
            # Match both "layers.X." at start and ".layers.X." in middle
            if (
                name.startswith(f"layers.{idx}.")
                or f".layers.{idx}." in name
                or name.startswith(f"h.{idx}.")
                or f".h.{idx}." in name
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
    print(f"  Experiment 3: {MODEL_NAME} + {DATASET_NAME}")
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
        # Try alternative naming
        all_names = get_linear_layer_names(model.base_model)
        print(f"  All linear layers ({len(all_names)}):")
        for n in all_names[:10]:
            print(f"    {n}")
        print("  Could not find layer subset, using first 20 layers")
        layer_names = all_names[:20]
        target_modules = set(layer_names)

    subset_params = sum(
        p.numel() for n, p in model.base_model.named_parameters()
        if any(ln in n for ln in layer_names)
    )
    print(f"  Layer subset: {len(layer_names)} linear layers, ~{subset_params:,} params")
    for name in layer_names[:5]:
        print(f"    {name}")
    if len(layer_names) > 5:
        print(f"    ... ({len(layer_names) - 5} more)")

    # Prepare dataset
    print("Preparing dataset...")
    dataset = prepare_dataset(
        dataset_name=DATASET_NAME,
        tokenizer_name=MODEL_NAME,
        n_samples=N_SAMPLES,
        max_length=MAX_LENGTH,
    )
    print(f"  Dataset: {len(dataset)} samples, {MAX_LENGTH} tokens each")

    # Collect bergson scores (with target_modules to select layer subset)
    bergson_result: BergsonResult = collect_bergson_scores(
        model=model,
        dataset=dataset,
        output_path=out / "bergson",
        max_length=MAX_LENGTH,
        target_modules=target_modules,
    )

    # Collect dattri scores (with layer_name to select matching layers)
    dattri_result: DattriResult = collect_dattri_scores(
        model=model,
        dataset=dataset,
        layer_names=layer_names,
        max_length=MAX_LENGTH,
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
    passed = print_metrics(metrics, title="SmolLM-135M Score Comparison")

    all_results = {
        "experiment": "smollm135m",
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
