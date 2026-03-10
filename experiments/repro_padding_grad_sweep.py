"""Sweep: gradient cosine similarity across different length combinations.

Vary both the short and long sequence lengths, measure grad cosine sim
between running the short sequence alone vs in a mixed batch.
"""

import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bergson.data import pad_and_tensor

MODEL = "allenai/OLMo-2-0425-1B"
DTYPE = torch.float32

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "sweeps", f"sweeps_{MODEL}")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "repro_padding_grad_sweep_results.txt")
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "repro_padding_grad_sweep_results.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)
_outfile = open(OUTPUT_FILE, "w")


def log(msg=""):
    print(msg)
    _outfile.write(msg + "\n")
    _outfile.flush()


device = torch.device("cuda:4" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=DTYPE, attn_implementation="sdpa",
).to(device)
model.eval()

vocab_size = tokenizer.vocab_size
rng = torch.Generator().manual_seed(42)

log(f"Model: {MODEL}, dtype: {DTYPE}")


def random_token_ids(length):
    """Sample random token IDs, avoiding 0 (padding value)."""
    return torch.randint(1, vocab_size, (length,), generator=rng).tolist()


def get_example_loss(mdl, x, y, idx=0):
    """Get loss for example `idx` in the batch."""
    logits = mdl(x).logits[:, :-1]
    masks = y[:, 1:] != -100
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y[:, 1:].flatten(),
        reduction="none",
    ).reshape_as(y[:, 1:])
    return per_token[idx][masks[idx]].sum()


def measure(short_len, long_len):
    """Measure grad cosine sim for a given short/long length combo.

    Memory-efficient: stores first-pass grads on CPU, computes cosine
    similarity incrementally to avoid materializing one big grad vector.
    """
    short_ids = random_token_ids(short_len)
    long_ids = random_token_ids(long_len)

    x_alone, y_alone, _ = pad_and_tensor([short_ids], device=device)
    x_mixed, y_mixed, _ = pad_and_tensor([short_ids, long_ids], device=device)

    # Pass 1: alone — clone grads in-place on their devices
    model.zero_grad()
    loss_alone = get_example_loss(model, x_alone, y_alone)
    loss_alone.backward()
    grads_alone = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            grads_alone[n] = p.grad.detach().clone()

    # Pass 2: mixed — compute cosine sim incrementally on GPU
    model.zero_grad()
    loss_mixed = get_example_loss(model, x_mixed, y_mixed)
    loss_mixed.backward()

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for n, p in model.named_parameters():
        if p.grad is not None and n in grads_alone:
            ga = grads_alone[n]
            gb = p.grad.detach()
            dot += (ga * gb).sum().item()
            norm_a_sq += (ga * ga).sum().item()
            norm_b_sq += (gb * gb).sum().item()

    del grads_alone
    cos_sim = dot / (norm_a_sq**0.5 * norm_b_sq**0.5 + 1e-12)
    loss_diff = (loss_mixed - loss_alone).abs().item()

    return cos_sim, loss_diff


# Sweep parameters
short_lengths = [4, 8, 16, 32, 64, 128]
long_lengths = list(range(4, 513, 4))

log(f"\nShort lengths: {short_lengths}")
log(f"Long lengths: {long_lengths[0]} to {long_lengths[-1]} (step 4)")
log()

# Header
header = f"{'short':>6s} {'long':>6s} {'ratio':>6s} {'cos_sim':>10s} {'loss_diff':>12s}"
log(header)
log("-" * len(header))

all_results = []

for short_len in short_lengths:
    for long_len in long_lengths:
        if long_len <= short_len:
            continue
        cos_sim, loss_diff = measure(short_len, long_len)
        ratio = long_len / short_len
        marker = " <<<" if cos_sim < 0.99 else ""
        log(
            f"{short_len:>6d} {long_len:>6d} {ratio:>6.1f}"
            f" {cos_sim:>10.6f} {loss_diff:>12.6f}{marker}"
        )
        all_results.append(
            {
                "short_len": short_len,
                "long_len": long_len,
                "ratio": ratio,
                "cos_sim": cos_sim,
                "loss_diff": loss_diff,
            }
        )
    log()  # blank line between short lengths

# Compute worst results for summary
N_WORST = 20
worst = sorted(all_results, key=lambda r: r["cos_sim"])[:N_WORST]

# Save JSON
with open(OUTPUT_JSON, "w") as f:
    json.dump(
        {
            "model": MODEL,
            "dtype": str(DTYPE),
            "short_lengths": short_lengths,
            "long_lengths_range": [long_lengths[0], long_lengths[-1], 4],
            "results": all_results,
        },
        f,
        indent=2,
    )

_outfile.close()

# Prepend summary to the top of the results file
summary_lines = []
summary_lines.append(f"{'=' * 60}")
summary_lines.append(f"Top {N_WORST} worst results by cosine similarity:")
summary_lines.append(f"{'=' * 60}")
summary_lines.append(header)
summary_lines.append("-" * len(header))
for r in worst:
    summary_lines.append(
        f"{r['short_len']:>6d} {r['long_len']:>6d} {r['ratio']:>6.1f}"
        f" {r['cos_sim']:>10.6f} {r['loss_diff']:>12.6f}"
    )
summary_lines.append("")

with open(OUTPUT_FILE, "r") as f:
    body = f.read()
with open(OUTPUT_FILE, "w") as f:
    f.write("\n".join(summary_lines) + "\n" + body)

print(f"\nResults saved to {OUTPUT_FILE}")
print(f"JSON saved to {OUTPUT_JSON}")

# ── Re-run with math-only SDPA backend ──────────────────────────
print("\n\n" + "=" * 60)
print("  Re-running with math-only SDPA backend")
print("=" * 60)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

OUTPUT_FILE_MATH = os.path.join(OUTPUT_DIR, "repro_padding_grad_sweep_math_only.txt")
OUTPUT_JSON_MATH = os.path.join(OUTPUT_DIR, "repro_padding_grad_sweep_math_only.json")
_outfile_math = open(OUTPUT_FILE_MATH, "w")


def log_math(msg=""):
    print(msg)
    _outfile_math.write(msg + "\n")
    _outfile_math.flush()


rng = torch.Generator().manual_seed(42)  # reset RNG to match first sweep

log_math(f"Model: {MODEL}, dtype: {DTYPE}, backend: math-only")
log_math(f"\nShort lengths: {short_lengths}")
log_math(f"Long lengths: {long_lengths[0]} to {long_lengths[-1]} (step 4)")
log_math()
log_math(header)
log_math("-" * len(header))

all_results_math = []
for short_len in short_lengths:
    for long_len in long_lengths:
        if long_len <= short_len:
            continue
        cos_sim, loss_diff = measure(short_len, long_len)
        ratio = long_len / short_len
        marker = " <<<" if cos_sim < 0.99 else ""
        log_math(
            f"{short_len:>6d} {long_len:>6d} {ratio:>6.1f}"
            f" {cos_sim:>10.6f} {loss_diff:>12.6f}{marker}"
        )
        all_results_math.append(
            {
                "short_len": short_len,
                "long_len": long_len,
                "ratio": ratio,
                "cos_sim": cos_sim,
                "loss_diff": loss_diff,
            }
        )
    log_math()

with open(OUTPUT_JSON_MATH, "w") as f:
    json.dump(
        {
            "model": MODEL,
            "dtype": str(DTYPE),
            "backend": "math-only",
            "short_lengths": short_lengths,
            "long_lengths_range": [long_lengths[0], long_lengths[-1], 4],
            "results": all_results_math,
        },
        f,
        indent=2,
    )

_outfile_math.close()
print(f"\nMath-only results saved to {OUTPUT_FILE_MATH}")
print(f"Math-only JSON saved to {OUTPUT_JSON_MATH}")

# ── Summary comparison ──────────────────────────────────────────
print(f"\n{'=' * 60}")
print("  Summary: default vs math-only SDPA")
print(f"{'=' * 60}")
print(f"{'short':>6s} {'long':>6s} {'cos_default':>12s} {'cos_math':>12s} {'diff':>10s}")
print("-" * 52)
for rd, rm in zip(all_results, all_results_math):
    diff = rm["cos_sim"] - rd["cos_sim"]
    print(
        f"{rd['short_len']:>6d} {rd['long_len']:>6d}"
        f" {rd['cos_sim']:>12.6f} {rm['cos_sim']:>12.6f} {diff:>+10.6f}"
    )