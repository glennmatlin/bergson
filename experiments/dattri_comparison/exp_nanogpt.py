"""Experiment 2: nanoGPT + Shakespeare — raw gradient inner product comparison.

Uses a small nanoGPT model (karpathy-style) on character-level Shakespeare data.
The model is wrapped in an HF-compatible interface for bergson compatibility.
"""

from __future__ import annotations

import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader

from experiments.dattri_comparison.compare import (
    BergsonResult,
    DattriResult,
    compare_gradients,
    compare_scores,
    get_linear_layer_names,
    print_metrics,
    save_results,
    setup_deterministic_attention,
)

N_SAMPLES = 100
MAX_LENGTH = 256
OUTPUT_DIR = Path("runs/dattri_comparison/nanogpt")


# ---------------------------------------------------------------------------
# nanoGPT model definition (karpathy-style, small config)
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.n_head = n_head
        self.n_embd = n_embd
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NanoGPT(nn.Module):
    """Minimal nanoGPT: char-level transformer LM."""

    def __init__(
        self,
        vocab_size: int = 65,
        block_size: int = 256,
        n_layer: int = 6,
        n_head: int = 6,
        n_embd: int = 384,
    ):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying
        self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    @property
    def device(self):
        return next(self.parameters()).device

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = tok_emb + pos_emb
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


# ---------------------------------------------------------------------------
# HF-compatible wrapper for bergson
# ---------------------------------------------------------------------------


class NanoGPTWrapper:
    """Wraps NanoGPT to look like a HuggingFace PreTrainedModel for bergson.

    bergson needs:
    - model.base_model (nn.Module with named_modules)
    - model(x).logits
    - model.device
    - model.requires_grad_() / model.zero_grad()
    - model.get_input_embeddings()
    - model.dtype (for get_gradient_dtype)
    """

    def __init__(self, gpt: NanoGPT):
        self._gpt = gpt
        # base_model is used by InMemoryCollector to find nn.Linear modules
        self.base_model = gpt

    def __call__(self, x, **kwargs):
        logits = self._gpt(x)
        return SimpleNamespace(logits=logits)

    @property
    def device(self):
        return next(self._gpt.parameters()).device

    @property
    def dtype(self):
        return next(self._gpt.parameters()).dtype

    def requires_grad_(self, val=True):
        self._gpt.requires_grad_(val)
        return self

    def zero_grad(self):
        self._gpt.zero_grad()

    def get_input_embeddings(self):
        return self._gpt.wte

    def parameters(self):
        return self._gpt.parameters()

    def named_parameters(self):
        return self._gpt.named_parameters()

    def state_dict(self):
        return self._gpt.state_dict()

    def eval(self):
        self._gpt.eval()
        return self

    def train(self, mode=True):
        self._gpt.train(mode)
        return self


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------


def prepare_shakespeare_dataset(n_samples: int, block_size: int) -> HFDataset:
    """Load Shakespeare char-level data from dattri and convert to bergson format."""
    from dattri.benchmark.datasets.shakespeare_char import create_shakespeare_dataset

    train_ds, _ = create_shakespeare_dataset(".")

    # Convert to HF dataset with input_ids and length columns
    all_input_ids = []
    for i in range(min(n_samples, len(train_ds))):
        x, _ = train_ds[i]
        all_input_ids.append(x.tolist())

    ds = HFDataset.from_dict({
        "input_ids": all_input_ids,
        "length": [block_size] * len(all_input_ids),
    })
    return ds


# ---------------------------------------------------------------------------
# Bergson collection (using wrapper)
# ---------------------------------------------------------------------------


def collect_bergson_scores_nanogpt(
    wrapper: NanoGPTWrapper,
    dataset: HFDataset,
    output_path: Path,
    max_length: int,
) -> BergsonResult:
    """Collect bergson gradients using the NanoGPTWrapper."""
    from bergson.collector.collector import CollectorComputer
    from bergson.collector.in_memory_collector import InMemoryCollector
    from bergson.config import IndexConfig
    from bergson.data import allocate_batches
    from bergson.gradients import GradientProcessor

    output_path.mkdir(parents=True, exist_ok=True)
    partial_path = Path(str(output_path) + ".part")
    partial_path.mkdir(parents=True, exist_ok=True)

    index_cfg = IndexConfig(
        run_path=str(output_path),
        model="dummy",
        projection_dim=0,
        skip_preconditioners=True,
        normalizer="none",
        precision="fp32",
        loss_fn="ce",
        loss_reduction="mean",
        label_smoothing=0.0,
        token_batch_size=max_length,
    )

    processor = GradientProcessor(projection_dim=None)

    # Exclude lm_head since it shares weights with wte (embedding)
    # bergson hooks into nn.Linear but lm_head.weight == wte.weight
    collector = InMemoryCollector(
        model=wrapper.base_model,
        processor=processor,
        data=dataset,
        cfg=index_cfg,
        filter_modules="lm_head",
    )

    batches = allocate_batches(dataset["length"], max_length)
    computer = CollectorComputer(
        model=wrapper,
        data=dataset,
        collector=collector,
        batches=batches,
        cfg=index_cfg,
    )

    print("  [bergson] Collecting gradients...")
    computer.run_with_collector_hooks(desc="bergson nanogpt gradients")

    grad_dict = collector.gradients
    module_names = list(grad_dict.keys())

    all_grads = torch.cat(
        [grad_dict[m].flatten(1).float() for m in module_names], dim=1
    )
    print(f"  [bergson] Gradient shape: {all_grads.shape}")

    all_grads_gpu = all_grads.cuda()
    scores = (all_grads_gpu @ all_grads_gpu.T).cpu()

    return BergsonResult(scores=scores, grad_dict=grad_dict, module_names=module_names)


# ---------------------------------------------------------------------------
# Dattri collection
# ---------------------------------------------------------------------------


def collect_dattri_scores_nanogpt(
    gpt: NanoGPT,
    dataset: HFDataset,
    layer_names: list[str],
) -> DattriResult:
    """Collect dattri gradients for nanoGPT.

    Uses requires_grad to select target parameters instead of dattri's
    layer_name parameter (which triggers partial_param and can produce
    incorrect gradients).
    """
    from dattri.algorithm.base import BaseInnerProductAttributor
    from dattri.task import AttributionTask

    model_device = next(gpt.parameters()).device

    def loss_func(params, data_target_pair):
        x, y = data_target_pair
        x = x.to(model_device)
        y = y.to(model_device)
        logits = torch.func.functional_call(gpt, params, (x,))
        # NanoGPT returns raw logits, not an object with .logits
        shift_logits = logits[:, :-1].contiguous()
        shift_labels = y[:, 1:].contiguous()
        loss = nn.CrossEntropyLoss(ignore_index=-100)(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        return loss

    # Exclude lm_head (weight-tied with wte)
    target_module_names = [n for n in layer_names if n != "lm_head"]
    target_param_names = {f"{n}.weight" for n in target_module_names}

    # Control which parameters are differentiated via requires_grad
    orig_requires_grad = {n: p.requires_grad for n, p in gpt.named_parameters()}
    gpt.requires_grad_(False)
    for name, param in gpt.named_parameters():
        if name in target_param_names:
            param.requires_grad_(True)

    task = AttributionTask(
        loss_func=loss_func,
        model=gpt,
        checkpoints=gpt.state_dict(),
    )

    # No layer_name — param selection via requires_grad
    attributor = BaseInnerProductAttributor(
        task=task,
        device="cuda",
    )

    # Build DataLoader
    dataset.set_format(type="torch", columns=["input_ids"])

    def collate_fn(batch):
        input_ids = torch.stack([item["input_ids"] for item in batch])
        labels = input_ids.clone()
        return (input_ids, labels)

    loader = DataLoader(dataset, batch_size=len(dataset), collate_fn=collate_fn)

    print("  [dattri] Computing per-sample gradients...")
    all_grads = []
    for batch_data in loader:
        batch_data_device = tuple(d.to("cuda").unsqueeze(0) for d in batch_data)
        batch_grads = attributor.generate_train_rep(ckpt_idx=0, data=batch_data_device)
        all_grads.append(batch_grads.detach().cpu())
    grad_tensor = torch.cat(all_grads, dim=0).float()
    print(f"  [dattri] Gradient shape: {grad_tensor.shape}")

    # Compute score matrix
    grad_gpu = grad_tensor.cuda()
    scores = (grad_gpu @ grad_gpu.T).cpu().float()

    # Restore original requires_grad state
    for n, p in gpt.named_parameters():
        p.requires_grad_(orig_requires_grad[n])

    return DattriResult(scores=scores, grad_tensor=grad_tensor)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run(
    force_math_sdpa: bool = True,
    output_dir: Path | None = None,
) -> bool:
    setup_deterministic_attention(force_math_sdpa)
    out = output_dir or OUTPUT_DIR

    sdpa_mode = "math" if force_math_sdpa else "default"
    print(f"\n{'#' * 60}")
    print(f"  Experiment 2: nanoGPT + Shakespeare (char-level)")
    print(f"  N={N_SAMPLES}, max_length={MAX_LENGTH}, SDPA={sdpa_mode}")
    print(f"{'#' * 60}\n")

    # Create nanoGPT model (small config for testing)
    print("Creating nanoGPT model...")
    gpt = NanoGPT(
        vocab_size=65,
        block_size=MAX_LENGTH,
        n_layer=6,
        n_head=6,
        n_embd=384,
    ).float().cuda()

    n_params = sum(p.numel() for p in gpt.parameters())
    print(f"  Model parameters: {n_params:,}")

    wrapper = NanoGPTWrapper(gpt)
    wrapper.requires_grad_(False)
    wrapper.get_input_embeddings().requires_grad_(True)

    # Prepare dataset
    print("Preparing Shakespeare dataset...")
    dataset = prepare_shakespeare_dataset(N_SAMPLES, MAX_LENGTH)
    print(f"  Dataset: {len(dataset)} samples, {MAX_LENGTH} tokens each")

    # Discover layers (exclude lm_head due to weight tying)
    all_layers = get_linear_layer_names(gpt)
    layer_names = [n for n in all_layers if n != "lm_head"]
    print(f"  Linear layers (excl. lm_head): {len(layer_names)}")
    for name in layer_names[:5]:
        print(f"    {name}")
    if len(layer_names) > 5:
        print(f"    ... ({len(layer_names) - 5} more)")

    # Collect bergson scores
    bergson_result = collect_bergson_scores_nanogpt(
        wrapper=wrapper,
        dataset=dataset,
        output_path=out / "bergson",
        max_length=MAX_LENGTH,
    )

    # Collect dattri scores
    dattri_result = collect_dattri_scores_nanogpt(
        gpt=gpt,
        dataset=dataset,
        layer_names=layer_names,
    )

    # Sanity check: compare raw gradient vectors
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
    passed = print_metrics(metrics, title="nanoGPT Score Comparison")

    all_results = {
        "experiment": "nanogpt",
        "model": "nanoGPT (6L, 6H, 384E)",
        "dataset": "Shakespeare (char-level)",
        "n_samples": N_SAMPLES,
        "max_length": MAX_LENGTH,
        "n_params": n_params,
        "gradient_sanity_check": grad_check,
        "score_metrics": metrics,
        "passed": passed,
    }
    save_results(all_results, out)

    return passed


if __name__ == "__main__":
    passed = run()
    sys.exit(0 if passed else 1)
