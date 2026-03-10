"""Sweep: gradient cosine similarity using real text from pile-10k.

Load NeelNanda/pile-10k, tokenize documents, then sample pairs of documents
and measure how much the short document's gradient diverges when batched
with the long document vs run alone.
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from bergson.data import pad_and_tensor

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="EleutherAI/pythia-14m-deduped")
parser.add_argument("--n_trials", type=int, default=200)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--max_len", type=int, default=512,
                    help="Truncate documents longer than this")
parser.add_argument("--min_len", type=int, default=4,
                    help="Skip documents shorter than this")
parser.add_argument("--force_math_sdp", action="store_true",
                    help="Disable flash & mem-efficient SDPA, forcing math kernel")
args = parser.parse_args()

DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
DTYPE = DTYPE_MAP[args.dtype]
MODEL = args.model

if args.force_math_sdp:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, f"sweeps_{MODEL}")
_suffix = f"_{args.dtype}"
if args.force_math_sdp:
    _suffix += "_math_sdp"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, f"real_text_sweep{_suffix}_results.txt"
)
OUTPUT_JSON = OUTPUT_FILE.replace(".txt", ".json")
os.makedirs(OUTPUT_DIR, exist_ok=True)
_outfile = open(OUTPUT_FILE, "w")


def log(msg=""):
    print(msg)
    _outfile.write(msg + "\n")
    _outfile.flush()


device = torch.device(args.device if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL)

model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=DTYPE, attn_implementation="sdpa"
).to(device)
model.eval()

# Load and tokenize pile-10k
log("Loading NeelNanda/pile-10k...")
dataset = load_dataset("NeelNanda/pile-10k", split="train")

log("Tokenizing...")
all_docs = []
for row in dataset:
    ids = tokenizer(row["text"])["input_ids"]
    if len(ids) < args.min_len:
        continue
    if len(ids) > args.max_len:
        ids = ids[:args.max_len]
    all_docs.append(ids)

log(f"Documents after filtering: {len(all_docs)}")
lengths = [len(d) for d in all_docs]
log(f"Length range: {min(lengths)} - {max(lengths)}")
log(f"Model: {MODEL}, dtype: {DTYPE}, force_math_sdp: {args.force_math_sdp}")
log(f"Trials: {args.n_trials}, Seed: {args.seed}")

rng = random.Random(args.seed)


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


def measure(short_ids, long_ids):
    """Measure grad cosine sim for a given token pair."""
    x_alone, y_alone, _ = pad_and_tensor([short_ids], device=device)
    x_mixed, y_mixed, _ = pad_and_tensor(
        [short_ids, long_ids], device=device
    )

    # Pass 1: alone
    model.zero_grad()
    loss_alone = get_example_loss(model, x_alone, y_alone)
    loss_alone.backward()
    grads_alone = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            grads_alone[n] = p.grad.detach().clone()

    # Pass 2: mixed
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


# Sample pairs: pick two random docs, shorter one goes first
log()
header = (
    f"{'trial':>6s} {'short':>6s} {'long':>6s} {'ratio':>6s}"
    f" {'cos_sim':>10s} {'loss_diff':>12s}"
)
log(header)
log("-" * len(header))

all_results = []

for trial in range(args.n_trials):
    i, j = rng.sample(range(len(all_docs)), 2)
    doc_a, doc_b = all_docs[i], all_docs[j]
    if len(doc_a) > len(doc_b):
        doc_a, doc_b = doc_b, doc_a
    short_len = len(doc_a)
    long_len = len(doc_b)
    ratio = long_len / short_len

    cos_sim, loss_diff = measure(doc_a, doc_b)
    marker = " <<<" if cos_sim < 0.99 else ""
    log(
        f"{trial:>6d} {short_len:>6d} {long_len:>6d} {ratio:>6.1f}"
        f" {cos_sim:>10.6f} {loss_diff:>12.6f}{marker}"
    )
    all_results.append({
        "trial": trial,
        "short_len": short_len,
        "long_len": long_len,
        "ratio": ratio,
        "cos_sim": cos_sim,
        "loss_diff": loss_diff,
    })

# Summary stats
cos_sims = [r["cos_sim"] for r in all_results]
loss_diffs = [r["loss_diff"] for r in all_results]
cos_tensor = torch.tensor(cos_sims)
loss_tensor = torch.tensor(loss_diffs)

_outfile.close()

# Build summary
summary_lines = []
summary_lines.append(f"{'=' * 60}")
summary_lines.append("Summary:")
summary_lines.append(f"{'=' * 60}")
summary_lines.append(
    f"  Cos sim:   mean={cos_tensor.mean():.6f}  std={cos_tensor.std():.6f}"
    f"  min={cos_tensor.min():.6f}  max={cos_tensor.max():.6f}"
)
summary_lines.append(
    f"  Loss diff: mean={loss_tensor.mean():.6f}  std={loss_tensor.std():.6f}"
    f"  min={loss_tensor.min():.6f}  max={loss_tensor.max():.6f}"
)

# Worst N
N_WORST = 20
worst = sorted(all_results, key=lambda r: r["cos_sim"])[:N_WORST]
summary_lines.append("")
summary_lines.append(f"Top {N_WORST} worst by cosine similarity:")
summary_lines.append(header)
summary_lines.append("-" * len(header))
for r in worst:
    summary_lines.append(
        f"{r['trial']:>6d} {r['short_len']:>6d} {r['long_len']:>6d}"
        f" {r['ratio']:>6.1f} {r['cos_sim']:>10.6f}"
        f" {r['loss_diff']:>12.6f}"
    )
summary_lines.append("")

# Prepend summary to the top of the results file
with open(OUTPUT_FILE, "r") as f:
    body = f.read()
with open(OUTPUT_FILE, "w") as f:
    f.write("\n".join(summary_lines) + "\n" + body)

# Save JSON
with open(OUTPUT_JSON, "w") as f:
    json.dump(
        {
            "model": MODEL,
            "dtype": str(DTYPE),
            "force_math_sdp": args.force_math_sdp,
            "n_trials": args.n_trials,
            "seed": args.seed,
            "max_len": args.max_len,
            "min_len": args.min_len,
            "n_docs": len(all_docs),
            "results": all_results,
        },
        f,
        indent=2,
    )

print(f"\nResults saved to {OUTPUT_FILE}")
print(f"JSON saved to {OUTPUT_JSON}")