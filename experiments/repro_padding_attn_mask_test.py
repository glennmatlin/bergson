"""Test whether passing an explicit attention_mask fixes the padding divergence.

Compare three conditions for the short sequence:
  1. Alone (batch size 1, no padding) — the ground truth
  2. Mixed batch, NO attention_mask — known to diverge
  3. Mixed batch, WITH attention_mask — does masking fix it?
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bergson.data import pad_and_tensor

MODEL = "EleutherAI/pythia-14m-deduped"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

short_text = "The capital of France is Paris."
long_text = (
    "Gravity is a force that pulls objects toward each other."
    " The more massive an object, the stronger its pull."
)


def get_short_loss_and_grads(model, x, y, attention_mask=None):
    """Forward pass with optional attention_mask, return short seq loss + grads."""
    model.zero_grad()
    if attention_mask is not None:
        logits = model(x, attention_mask=attention_mask).logits[:, :-1]
    else:
        logits = model(x).logits[:, :-1]

    masks = y[:, 1:] != -100
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y[:, 1:].flatten(),
        reduction="none",
    ).reshape_as(y[:, 1:])

    loss = per_token[0][masks[0]].sum()
    per_token_vals = per_token[0][masks[0]].detach()

    loss.backward()
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach().flatten())
    grad_vec = torch.cat(grads).float()

    return per_token_vals, grad_vec


def cos_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


for math_only in [False, True]:
  for dtype in [torch.bfloat16, torch.float32]:
    if math_only:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    else:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    backend_label = "math-only" if math_only else "default"
    print(f"\n{'=' * 60}")
    print(f"dtype={dtype}, backend={backend_label}")
    print(f"{'=' * 60}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    model.eval()

    short_ids = tokenizer(short_text)["input_ids"]
    long_ids = tokenizer(long_text)["input_ids"]

    x_alone, y_alone, _ = pad_and_tensor([short_ids], device=device)
    x_mixed, y_mixed, _ = pad_and_tensor([short_ids, long_ids], device=device)

    # Build attention mask: 1 for real tokens, 0 for padding (pad value = 0)
    attn_mask = (x_mixed != 0).long()

    # 1. Alone (ground truth)
    pt_alone, grads_alone = get_short_loss_and_grads(model, x_alone, y_alone)

    # 2. Mixed, no mask
    pt_no_mask, grads_no_mask = get_short_loss_and_grads(model, x_mixed, y_mixed)

    # 3. Mixed, with mask
    pt_with_mask, grads_with_mask = get_short_loss_and_grads(
        model, x_mixed, y_mixed, attention_mask=attn_mask
    )

    print(f"\nPer-token losses (alone):     {pt_alone}")
    print(f"Per-token losses (no mask):   {pt_no_mask}")
    print(f"Per-token losses (with mask): {pt_with_mask}")

    print(f"\nMax loss diff (no mask vs alone):   {(pt_no_mask - pt_alone).abs().max().item():.6e}")
    print(f"Max loss diff (with mask vs alone): {(pt_with_mask - pt_alone).abs().max().item():.6e}")

    print(f"\nGrad cosine sim (no mask vs alone):   {cos_sim(grads_no_mask, grads_alone):.6f}")
    print(f"Grad cosine sim (with mask vs alone): {cos_sim(grads_with_mask, grads_alone):.6f}")

    print(f"\nGrad rel L2 diff (no mask vs alone):   {(grads_no_mask - grads_alone).norm().item() / grads_alone.norm().item():.6f}")
    print(f"Grad rel L2 diff (with mask vs alone): {(grads_with_mask - grads_alone).norm().item() / grads_alone.norm().item():.6f}")

    del model
