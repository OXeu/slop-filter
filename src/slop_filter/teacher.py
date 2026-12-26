"""Stage 2: Pretrained multilingual encoder Teacher fine-tuning & soft-label generation.

Runs on local GPU (AMD RX 7900 XTX ROCm BF16/FP16 or CUDA) against `work/annotated.jsonl`.
Evaluates on TRUE Leave-Source-Out `ood` split and `benchmarks/blind_gold.json`, then
infers calibrated 8-dim soft logits across the large unlabeled `train`-only pool.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .metrics import evaluate_adversarial_unseen, evaluate_blind_gold, evaluate_multilabel, sigmoid_np
from .taxonomy import NUM_DIMS

_RE_MD_H = re.compile(r"(?m)^\s*#{1,6}\s+")
_RE_MD_B = re.compile(r"\*\*([^*]+)\*\*")


def _augment_text(text: str, rng: random.Random) -> str:
    """Bilingual format-invariance augmentation preventing punctuation/layout shortcuts."""
    s = text
    r = rng.random()
    if r < 0.25:
        if s.endswith(("。", ".")):
            s = s[:-1]
        elif s and "\u4e00" <= s[-1] <= "\u9fff":
            s = s + "。"
        elif s and s[-1].isascii() and s[-1].isalnum():
            s = s + "."
    elif r < 0.48:
        if "\n\n" in s:
            s = s.replace("\n\n", "\n", 1)
        elif "。" in s:
            s = s.replace("。", "。\n", 1)
        elif ". " in s:
            s = s.replace(". ", ".\n", 1)
    elif r < 0.68:
        s = _RE_MD_H.sub("", s)
        s = _RE_MD_B.sub(r"\1", s)
    elif r < 0.84:
        s = s.replace("，", ",").replace("：", ":") if "，" in s else s.replace(", ", "，")
    else:
        if len(s) >= 12:
            pos = rng.randint(1, len(s) - 2)
            s = s[:pos] + "\u200b" + s[pos:]
    return s


def _encode_head_tail(
    tokenizer,
    texts: Sequence[str],
    max_length: int = 256,
    head_tokens: int = 160,
    short_slice_rng: Optional[random.Random] = None,
    short_slice_prob: float = 0.0,
    short_slice_min: int = 64,
    short_slice_max: int = 112,
    sample_labels: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, torch.Tensor]:
    """Encode texts with Head+Tail preservation (and optional short-slice alignment)."""
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 2
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    body_budget = max(max_length - 2, 2)
    head_b = min(head_tokens, body_budget - 1)
    tail_b = body_budget - head_b

    seqs: List[List[int]] = []
    max_len_batch = 1
    raw_enc = tokenizer(list(texts), add_special_tokens=False, truncation=False)
    for idx, ids in enumerate(raw_enc["input_ids"]):
        if (
            short_slice_rng is not None
            and short_slice_prob > 0.0
            and len(ids) > short_slice_min
            and short_slice_rng.random() < short_slice_prob
        ):
            is_clean = True
            if sample_labels is not None:
                lbl = sample_labels[idx]
                is_clean = bool(float(np.max(lbl[:4])) < 0.25)
            # Only crop clean docs arbitrarily (noise docs only when already <= 1.25 * max_slice so we don't drop the noise!)
            if is_clean or len(ids) <= int(short_slice_max * 1.25):
                win_len = min(len(ids), short_slice_rng.randint(short_slice_min, short_slice_max))
                start = short_slice_rng.randint(0, len(ids) - win_len)
                ids = ids[start : start + win_len]
        if len(ids) > body_budget:
            ids = ids[:head_b] + ids[-tail_b:]
        full = [cls_id] + ids + [sep_id]
        seqs.append(full)
        if len(full) > max_len_batch:
            max_len_batch = len(full)

    B = len(seqs)
    input_ids = torch.full((B, max_len_batch), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_len_batch), dtype=torch.long)
    for i, seq in enumerate(seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
    return {"input_ids": input_ids, "attention_mask": attn_mask}

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BACKBONE = "xlm-roberta-base"


class AnnotatedTextDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, object]], has_labels: bool = True) -> None:
        self.texts = [str(r["text"]) for r in rows]
        self.ids = [str(r["id"]) for r in rows]
        self.has_labels = has_labels
        if has_labels:
            self.labels = np.asarray([r["labels"] for r in rows], dtype=np.float32)
        else:
            self.labels = np.zeros((len(rows), NUM_DIMS), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, np.ndarray, str]:
        return self.texts[idx], self.labels[idx], self.ids[idx]


class MultilingualTeacher(nn.Module):
    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        num_dims: int = NUM_DIMS,
        dropout: float = 0.15,
        pretrained: bool = True,
        tiny_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        if pretrained:
            self.encoder = AutoModel.from_pretrained(backbone)
            hidden = int(self.encoder.config.hidden_size)
        else:
            # Used exclusively for offline unit/smoke tests without downloading weights
            cfg = AutoConfig.from_pretrained(
                backbone,
                vocab_size=256,
                hidden_size=tiny_hidden,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=tiny_hidden * 2,
                max_position_embeddings=256,
            )
            self.encoder = AutoModel.from_config(cfg)
            hidden = tiny_hidden
        self.ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_dims)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(seq)
        pooled = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head(self.drop(self.ln(pooled)))


def fit_temperature_scaling(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Fit per-dimension temperature scalar `T > 0` minimizing BCE on validation split."""
    x = torch.from_numpy(logits.astype(np.float32))
    y = torch.from_numpy(np.clip(targets.astype(np.float32), 0.0, 1.0))
    temps = np.ones(x.shape[1], dtype=np.float32)
    for d in range(x.shape[1]):
        xd, yd = x[:, d], y[:, d]
        if float(yd.var()) < 1e-6:
            continue
        log_t = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.Adam([log_t], lr=0.05)
        for _ in range(150):
            opt.zero_grad()
            t = torch.clamp(torch.exp(log_t), 0.25, 4.0)
            loss = F.binary_cross_entropy_with_logits(xd / t, yd) + 0.005 * (log_t ** 2)
            loss.backward()
            opt.step()
        temps[d] = float(torch.clamp(torch.exp(log_t), 0.25, 4.0).item())
    return temps


def _select_amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_logits_batched(
    model: MultilingualTeacher,
    tokenizer,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 256,
    log_every: int = 0,
) -> np.ndarray:
    model.eval()
    amp_dtype = _select_amp_dtype(device)
    chunks: List[np.ndarray] = []
    n_batches = (len(texts) + batch_size - 1) // batch_size if texts else 0
    t0 = time.monotonic()
    for b_idx, start in enumerate(range(0, len(texts), batch_size), 1):
        batch_txt = list(texts[start : start + batch_size])
        enc = _encode_head_tail(tokenizer, batch_txt, max_length=max_length)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(input_ids, attn_mask)
        else:
            logits = model(input_ids, attn_mask)
        chunks.append(logits.float().cpu().numpy())
        if log_every and (b_idx % log_every == 0 or b_idx == n_batches):
            done = min(start + batch_size, len(texts))
            dt = max(time.monotonic() - t0, 1e-3)
            print(f"    [infer {b_idx}/{n_batches}] {done}/{len(texts)} ({done/dt:.1f} txt/s)", flush=True)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, NUM_DIMS), dtype=np.float32)


def train_teacher(
    annotated_path: Path,
    out_dir: Path,
    backbone: str = DEFAULT_BACKBONE,
    epochs: int = 4,
    batch_size: int = 24,
    eval_batch_size: int = 64,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    max_length: int = 256,
    short_slice_prob: float = 0.25,
    seed: int = 42,
    blind_gold_path: Optional[Path] = ROOT / "benchmarks" / "blind_gold.json",
    train_logits_out: Optional[Path] = None,
    unlabeled_path: Optional[Path] = None,
    soft_labels_out: Optional[Path] = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not annotated_path.is_file():
        raise FileNotFoundError(
            f"Annotated file not found: {annotated_path}. Run `python scripts/annotate.py` first."
        )

    train_rows: List[Dict[str, object]] = []
    val_rows: List[Dict[str, object]] = []
    ood_rows: List[Dict[str, object]] = []
    with annotated_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sp = r.get("split")
            if sp == "train":
                train_rows.append(r)
            elif sp == "val":
                val_rows.append(r)
            elif sp == "ood":
                ood_rows.append(r)

    if not train_rows or not val_rows:
        raise ValueError(
            f"Need non-empty train and val splits in {annotated_path} "
            f"(got train={len(train_rows)}, val={len(val_rows)}, ood={len(ood_rows)})."
        )

    print(f"Teacher backbone={backbone} device={device} amp={amp_dtype}")
    print(f"Splits: train={len(train_rows)} val={len(val_rows)} ood={len(ood_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = MultilingualTeacher(backbone=backbone, num_dims=NUM_DIMS).to(device)

    aug_rng = random.Random(seed)

    def collate(batch):
        texts, labels, _ids = zip(*batch)
        aug_texts = [_augment_text(t, aug_rng) if aug_rng.random() < 0.40 else t for t in texts]
        enc = _encode_head_tail(
            tokenizer,
            aug_texts,
            max_length=max_length,
            short_slice_rng=aug_rng,
            short_slice_prob=short_slice_prob,
            sample_labels=labels,
        )
        return enc["input_ids"], enc["attention_mask"], torch.from_numpy(np.stack(labels, axis=0))

    train_loader = DataLoader(
        AnnotatedTextDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=False,
    )
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * 0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_texts = [str(r["text"]) for r in val_rows]
    val_targets = np.asarray([r["labels"] for r in val_rows], dtype=np.float32)

    best_score = -1.0
    best_path = out_dir / "teacher_best.pt"
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for input_ids, attn_mask, y in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(input_ids, attn_mask)
                    loss = F.binary_cross_entropy_with_logits(logits, y)
            else:
                logits = model(input_ids, attn_mask)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            step += 1
            if step % 100 == 0:
                avg_l = running_loss / max(step - (epoch - 1) * len(train_loader), 1)
                print(
                    f"    [epoch {epoch}/{epochs} step {step}/{total_steps}] "
                    f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        val_logits = predict_logits_batched(model, tokenizer, val_texts, device, eval_batch_size, max_length)
        val_metrics = evaluate_multilabel(sigmoid_np(val_logits), val_targets)
        macro = float(val_metrics["macro_pr_auc_all8"] or 0.0)
        print(
            f"  [epoch {epoch}/{epochs}] loss={running_loss/len(train_loader):.4f} "
            f"val_macro_pr_auc={macro:.4f}"
        )
        if macro >= best_score:
            best_score = macro
            torch.save(
                {
                    "backbone": backbone,
                    "state_dict": model.state_dict(),
                    "max_length": max_length,
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_logits = predict_logits_batched(model, tokenizer, val_texts, device, eval_batch_size, max_length)
    cal_temps = fit_temperature_scaling(val_logits, val_targets)
    val_metrics_cal = evaluate_multilabel(sigmoid_np(val_logits / cal_temps), val_targets)

    report: Dict[str, object] = {
        "backbone": backbone,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "ood_count": len(ood_rows),
        "cal_temps": [round(float(t), 4) for t in cal_temps],
        "val_metrics": val_metrics_cal,
    }

    if ood_rows:
        ood_texts = [str(r["text"]) for r in ood_rows]
        ood_targets = np.asarray([r["labels"] for r in ood_rows], dtype=np.float32)
        ood_logits = predict_logits_batched(model, tokenizer, ood_texts, device, eval_batch_size, max_length)
        report["ood_metrics"] = evaluate_multilabel(sigmoid_np(ood_logits / cal_temps), ood_targets)

    if blind_gold_path is not None and blind_gold_path.is_file():
        def _score_one(text: str) -> Sequence[float]:
            lg = predict_logits_batched(model, tokenizer, [text], device, 1, max_length)[0]
            return sigmoid_np(lg / cal_temps)
        report["blind_gold"] = evaluate_blind_gold(_score_one, blind_gold_path, threshold=0.5)

    adv_path = ROOT / "benchmarks" / "adversarial_unseen.json"
    if adv_path.is_file():
        def _score_adv(text: str) -> Sequence[float]:
            lg = predict_logits_batched(model, tokenizer, [text], device, 1, max_length)[0]
            return sigmoid_np(lg / cal_temps)
        report["adversarial_unseen"] = evaluate_adversarial_unseen(_score_adv, adv_path, threshold=0.5)

    np.save(out_dir / "cal_temps.npy", cal_temps)

    if train_logits_out is not None:
        print(f"Running Teacher soft-label inference on train split ({len(train_rows)} rows)...")
        tr_ids = [str(r["id"]) for r in train_rows]
        tr_texts = [str(r["text"]) for r in train_rows]
        tr_raw = predict_logits_batched(
            model, tokenizer, tr_texts, device, eval_batch_size * 2, max_length, log_every=100
        )
        tr_cal = (tr_raw / cal_temps).astype(np.float16)
        train_logits_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(train_logits_out, ids=np.asarray(tr_ids), logits=tr_cal)
        report["train_logits"] = {
            "path": str(train_logits_out),
            "count": len(tr_ids),
        }

    if unlabeled_path is not None and soft_labels_out is not None and unlabeled_path.is_file():
        print(f"Running Teacher soft-label inference on {unlabeled_path}...")
        ids: List[str] = []
        texts: List[str] = []
        with unlabeled_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ids.append(str(obj["id"]))
                texts.append(str(obj["text"]))
        raw_logits = predict_logits_batched(
            model, tokenizer, texts, device, eval_batch_size * 2, max_length, log_every=100
        )
        cal_logits = (raw_logits / cal_temps).astype(np.float16)
        soft_labels_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(soft_labels_out, ids=np.asarray(ids), logits=cal_logits)
        report["soft_labels"] = {
            "path": str(soft_labels_out),
            "count": len(ids),
        }

    (out_dir / "teacher_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
