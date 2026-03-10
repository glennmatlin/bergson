"""Experiment 1: Pythia-14m + Pile-10k — raw gradient inner product comparison."""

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
    filter_layer_names,
    get_linear_layer_names,
    prepare_dataset,
    print_metrics,
    save_results,
    setup_deterministic_attention,
)

MODEL_NAME = "EleutherAI/pythia-14m"
DATASET_NAME = "NeelNanda/pile-10k"
N_SAMPLES = 100
MAX_LENGTH = 128
OUTPUT_DIR = Path("runs/dattri_comparison/pythia14m")


def run(
    force_math_sdpa: bool = True,
    output_dir: Path | None = None,
) -> bool:
    setup_deterministic_attention(force_math_sdpa)
    out = output_dir or OUTPUT_DIR

    sdpa_mode = "math" if force_math_sdpa else "default"
    print(f"\n{'#' * 60}")
    print(f"  Experiment 1: {MODEL_NAME} + {DATASET_NAME}")
    print(f"  N={N_SAMPLES}, max_length={MAX_LENGTH}, SDPA={sdpa_mode}")
    print(f"{'#' * 60}\n")

    # Load model in fp32
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32, device_map="cuda"
    )
    model.requires_grad_(False)
    model.get_input_embeddings().requires_grad_(True)

    # Prepare dataset
    print("Preparing dataset...")
    dataset = prepare_dataset(
        dataset_name=DATASET_NAME,
        tokenizer_name=MODEL_NAME,
        n_samples=N_SAMPLES,
        max_length=MAX_LENGTH,
    )
    print(f"  Dataset: {len(dataset)} samples, {MAX_LENGTH} tokens each")

    # Discover layers
    layer_names = get_linear_layer_names(model.base_model)
    print(f"  Linear layers: {len(layer_names)}")
    for name in layer_names[:5]:
        print(f"    {name}")
    if len(layer_names) > 5:
        print(f"    ... ({len(layer_names) - 5} more)")

    # Collect bergson scores
    bergson_result: BergsonResult = collect_bergson_scores(
        model=model,
        dataset=dataset,
        output_path=out / "bergson",
        max_length=MAX_LENGTH,
    )

    # Collect dattri scores
    dattri_result: DattriResult = collect_dattri_scores(
        model=model,
        dataset=dataset,
        layer_names=layer_names,
        max_length=MAX_LENGTH,
    )

    # Sanity check: compare raw gradient vectors for sample 0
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
    passed = print_metrics(metrics, title="Pythia-14m Score Comparison")

    # Save results
    all_results = {
        "experiment": "pythia14m",
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "n_samples": N_SAMPLES,
        "max_length": MAX_LENGTH,
        "gradient_sanity_check": grad_check,
        "score_metrics": metrics,
        "passed": passed,
    }
    save_results(all_results, out)

    return passed


if __name__ == "__main__":
    passed = run()
    sys.exit(0 if passed else 1)
