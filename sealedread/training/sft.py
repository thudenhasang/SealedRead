"""SFT with LoRA (Mục 5).

LoRA r = 64, α = 128 on q, k, v, o, gate, up, down (Qwen3.5-4B: every linear layer, including
Gated DeltaNet); AdamW, lr 1e-4, 10 warm-up steps, cosine decay to 10%; 32 traces per step;
up to 3 epochs with early stopping on the validation traces; contexts 16K–24K; bf16; loss only
on target tokens, normalised per stream (see ``sft_data``). One adapter is shared by both
streams. Sequences longer than ``max_seq_len`` are skipped (counted).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch

from ..config import LoRAConfig, SFTConfig
from ..protocol.render import ID, REASON
from .sft_data import TrainItem


def apply_lora(model, lora: LoRAConfig, all_linear: bool = False):
    from peft import LoraConfig, get_peft_model

    target = "all-linear" if all_linear else list(lora.target_modules)
    cfg = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout, target_modules=target,
                     bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def item_loss(model, item: TrainItem, device, autocast_dtype=None) -> tuple[torch.Tensor, dict[str, float]]:
    """ℓ̄_ID + ℓ̄_REASON summed over the item's sequences (per-type token means)."""
    sums = {ID: None, REASON: None}
    counts = {ID: 0, REASON: 0}
    for seq in item.sequences:
        # label of token t is predicted from position t−1
        tgt_pos = [t for t, l in enumerate(seq.labels) if l != 0 and t > 0]
        if not tgt_pos:
            continue
        input_ids = torch.tensor([seq.ids], device=device)
        position_ids = torch.tensor([seq.positions], device=device)
        attn = torch.ones_like(input_ids)   # explicit mask: position gaps must not look like packed sequences
        keep = torch.tensor([t - 1 for t in tgt_pos], device=device)
        ctx = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_dtype else _nullctx()
        with ctx:
            out = model(input_ids=input_ids, position_ids=position_ids, attention_mask=attn, logits_to_keep=keep,
                        use_cache=False)
        logits = out.logits[0].float()
        targets = torch.tensor([seq.ids[t] for t in tgt_pos], device=device)
        nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        kinds = torch.tensor([seq.labels[t] for t in tgt_pos], device=device)
        for k in (ID, REASON):
            m = kinds == k
            if m.any():
                s = nll[m].sum()
                sums[k] = s if sums[k] is None else sums[k] + s
                counts[k] += int(m.sum())
    total = None
    parts = {}
    for k, name in ((ID, "loss_id"), (REASON, "loss_reason")):
        if counts[k]:
            v = sums[k] / counts[k]
            parts[name] = float(v.detach())
            total = v if total is None else total + v
    if total is None:
        total = torch.zeros((), device=device, requires_grad=True)
    return total, parts


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def lr_lambda(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


class SFTTrainer:
    def __init__(self, model, cfg: SFTConfig, lora: LoRAConfig | None = None, all_linear: bool = False,
                 log: Callable[[dict], None] | None = None) -> None:
        self.cfg = cfg
        self.device = next(model.parameters()).device
        if lora is not None:
            model = apply_lora(model, lora, all_linear=all_linear)
        self.model = model
        if cfg.gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            except Exception:  # noqa: BLE001 - tiny test models may not support it
                pass
        self.autocast = torch.bfloat16 if (cfg.bf16 and self.device.type == "cuda") else None
        self.log = log or (lambda d: print(json.dumps(d)))

    def _filter(self, items: list[TrainItem]) -> list[TrainItem]:
        keep = [it for it in items if all(len(s) <= self.cfg.max_seq_len for s in it.sequences)]
        if len(keep) < len(items):
            self.log({"skipped_too_long": len(items) - len(keep)})
        return keep

    @torch.no_grad()
    def evaluate(self, items: list[TrainItem]) -> float:
        self.model.eval()
        tot = 0.0
        for it in items:
            l, _ = item_loss(self.model, it, self.device, self.autocast)
            tot += float(l)
        self.model.train()
        return tot / max(1, len(items))

    def train(self, train_items: list[TrainItem], val_items: list[TrainItem] | None, out_dir: str | Path) -> dict:
        cfg = self.cfg
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        train_items = self._filter(train_items)
        val_items = self._filter(val_items or [])
        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        steps_per_epoch = math.ceil(len(train_items) / cfg.traces_per_step)
        total_steps = steps_per_epoch * cfg.max_epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_lambda(s, total_steps, cfg.warmup_steps, cfg.min_lr_ratio))
        best = float("inf")
        bad = 0
        step = 0
        history = []
        self.model.train()
        t0 = time.time()
        for epoch in range(cfg.max_epochs):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            for b in range(0, len(order), cfg.traces_per_step):
                batch = [train_items[i] for i in order[b:b + cfg.traces_per_step]]
                opt.zero_grad(set_to_none=True)
                agg = {"loss": 0.0, "loss_id": 0.0, "loss_reason": 0.0}
                for it in batch:
                    loss, parts = item_loss(self.model, it, self.device, self.autocast)
                    (loss / len(batch)).backward()
                    agg["loss"] += float(loss.detach()) / len(batch)
                    for k, v in parts.items():
                        agg[k] += v / len(batch)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                step += 1
                rec = {"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], **agg,
                       "elapsed_s": round(time.time() - t0, 1)}
                history.append(rec)
                self.log(rec)
                if cfg.eval_every_steps and val_items and step % cfg.eval_every_steps == 0:
                    v = self.evaluate(val_items)
                    self.log({"step": step, "val_loss": v})
            if val_items:
                v = self.evaluate(val_items)
                self.log({"epoch": epoch, "val_loss": v})
                history.append({"epoch": epoch, "val_loss": v})
                if v < best - 1e-6:
                    best, bad = v, 0
                    self.save(out_dir / "adapter")
                else:
                    bad += 1
                    if bad > cfg.early_stopping_patience - 1:
                        self.log({"early_stop_epoch": epoch})
                        break
            else:
                self.save(out_dir / "adapter")
        summary = {"steps": step, "best_val_loss": best if val_items else None, "config": asdict(cfg),
                   "n_train": len(train_items), "n_val": len(val_items), "history": history,
                   "train_time_s": time.time() - t0}
        with open(out_dir / "train_summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        return summary

    def save(self, path: str | Path) -> None:
        self.model.save_pretrained(str(path))
