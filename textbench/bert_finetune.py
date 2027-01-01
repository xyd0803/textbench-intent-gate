# -*- coding: utf-8 -*-
"""BERT 同口径对照 · B2 训练脚本（协议冻结载体）。

协议以本脚本顶部 PROTOCOL 常量区冻结，冻结后不可改；
本脚本文件的 SHA256 即协议指纹（run 时自动写入 out-dir 留账）。
依据：docs/16_BERT同口径对照方案.md §3（本地过程文档）。

云端用法（Cloud Studio T4 实例，/workspace 下已含 clean_v1/ 与 bert-base-chinese/）：
    python bert_finetune.py --data-dir /workspace --model-dir /workspace/bert-base-chinese --out-dir /workspace/bert_runs

断点续跑（实例停机后重开，从中断的 lr 继续）：
    python bert_finetune.py --data-dir /workspace --model-dir /workspace/bert-base-chinese \
        --out-dir /workspace/bert_runs --resume /workspace/bert_runs/lr2.0e-05/latest.pt

数据格式：clean_v1/train.txt 每行 `标题<TAB>label(0-9)`，与 RF/LR 基线严格同切分同口径。
评测纪律：网格选择只用 dev（Macro-F1），test 不参与选择（B3 才一次性评测）。
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# B1 训练协议（冻结后不可改；改本区即改协议，须重新评审）
# ---------------------------------------------------------------------------
PROTOCOL = {
    "task": "news title 10-class finetune on v1 anti-leakage split (same as RF/LR baseline)",
    "model": "bert-base-chinese + pooler_output -> Linear(768->10)",
    "lr_grid": [2e-5, 3e-5, 5e-5],
    "max_epochs": 5,
    "batch": 256,
    "seq_len": 38,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "precision": "fp32 (no AMP)",
    "seed_main": 20261231,
    "seeds_supplement": [42, 7],
    "selection_metric": "dev macro-F1 (best epoch checkpoint per lr)",
    "test_used_in_selection": False,
    "data": {
        "train": "clean_v1/train.txt",
        "dev": "clean_v1/dev.txt",
        "classes": "clean_v1/class.txt",
        "format": "title<TAB>label",
    },
}

CKPT_META_KEYS = ("lr", "epoch", "best_f1", "protocol_fingerprint")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_split(path: str):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            t, _, lab = line.rpartition("\t")
            texts.append(t)
            labels.append(int(lab))
    return texts, labels


def protocol_fingerprint(script_path: str) -> str:
    with open(script_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_dataset(tokenizer, texts, labels, seq_len):
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=seq_len,
        padding="max_length",
        return_tensors="pt",
    )
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))


def evaluate(model, loader, device):
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for input_ids, att, y in loader:
            out = model(
                input_ids=input_ids.to(device, non_blocking=True),
                attention_mask=att.to(device, non_blocking=True),
            )
            preds.append(out.logits.argmax(-1).cpu())
            golds.append(y)
    model.train()
    p = torch.cat(preds).numpy()
    g = torch.cat(golds).numpy()
    return accuracy_score(g, p), f1_score(g, p, average="macro")


def save_latest(path, model, opt, sched, lr, epoch, best_f1, fp):
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_np": np.random.get_state(),
            "rng_py": random.getstate(),
            **{k: v for k, v in zip(CKPT_META_KEYS, (lr, epoch, best_f1, fp))},
        },
        path,
    )


def train_one_lr(lr, args, tokenizer, train_ds, dev_ds, num_labels, device, fp):
    tag = f"lr{lr:.1e}".replace("e-0", "e-").replace("e+0", "e+")
    run_dir = os.path.join(args.out_dir, tag)
    os.makedirs(run_dir, exist_ok=True)
    history_path = os.path.join(run_dir, "dev_history.jsonl")

    seed_everything(PROTOCOL["seed_main"])
    model = BertForSequenceClassification.from_pretrained(
        args.model_dir, num_labels=num_labels
    ).to(device)

    g = torch.Generator()
    g.manual_seed(PROTOCOL["seed_main"])
    train_loader = DataLoader(
        train_ds,
        batch_size=PROTOCOL["batch"],
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        generator=g,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=PROTOCOL["batch"], shuffle=False, num_workers=2
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * PROTOCOL["max_epochs"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=PROTOCOL["weight_decay"]
    )
    sched = get_linear_schedule_with_warmup(
        opt,
        int(total_steps * PROTOCOL["warmup_ratio"]),
        total_steps,
    )

    epoch, best_f1 = 0, -1.0
    resumed = False
    if args.resume and os.path.isfile(args.resume):
        print(f"[resume] loading {args.resume}")
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng_torch"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
        np.random.set_state(ck["rng_np"])
        random.setstate(ck["rng_py"])
        epoch, best_f1 = ck["epoch"], ck["best_f1"]
        resumed = True
        print(f"[resume] lr={lr:g} 从 epoch {epoch} 继续, best dev F1={best_f1:.6f}")

    if resumed and os.path.isfile(history_path):
        mode = "a"
    else:
        mode = "w"
    history = open(history_path, mode, encoding="utf-8")

    t0 = time.perf_counter()
    while epoch < PROTOCOL["max_epochs"]:
        epoch += 1
        model.train()
        run_loss, seen = 0.0, 0
        for input_ids, att, y in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            att = att.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=att, labels=y)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), PROTOCOL["max_grad_norm"]
            )
            out.loss.backward()
            opt.step()
            sched.step()
            run_loss += out.loss.item() * y.size(0)
            seen += y.size(0)
        train_loss = run_loss / max(seen, 1)

        dev_acc, dev_f1 = evaluate(model, dev_loader, device)
        rec = {
            "lr": lr,
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "dev_acc": round(dev_acc, 6),
            "dev_f1_macro": round(dev_f1, 6),
            "elapsed_min": round((time.perf_counter() - t0) / 60, 1),
        }
        history.write(json.dumps(rec, ensure_ascii=False) + "\n")
        history.flush()
        print(f"[{tag}] epoch {epoch}: loss {train_loss:.4f} | "
              f"dev acc {dev_acc:.4f} | dev macro-F1 {dev_f1:.6f}")

        is_best = dev_f1 > best_f1
        if is_best:
            best_f1 = dev_f1
            torch.save(
                {"model": model.state_dict(), "lr": lr, "epoch": epoch,
                 "dev_f1_macro": best_f1, "protocol_fingerprint": fp},
                os.path.join(run_dir, "best.pt"),
            )
        save_latest(
            os.path.join(run_dir, "latest.pt"),
            model, opt, sched, lr, epoch, best_f1, fp,
        )
        if is_best:
            print(f"[{tag}] new best: dev macro-F1 {best_f1:.6f}")
    history.close()
    return {"lr": lr, "best_dev_f1": best_f1, "epochs": epoch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace")
    ap.add_argument("--model-dir", default="/workspace/bert-base-chinese")
    ap.add_argument("--out-dir", default="/workspace/bert_runs")
    ap.add_argument("--resume", default=None, help="某 lr 目录下 latest.pt 的路径")
    ap.add_argument("--lr", type=float, default=None, help="只跑单个 lr（默认跑全网格）")
    ap.add_argument("--script", default=__file__, help="协议指纹取本文件 SHA256")
    args = ap.parse_args()

    fp = protocol_fingerprint(args.script)
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "protocol_fingerprint.txt"), "w") as f:
        f.write(fp + "\n")

    print("=== B2 训练 · 协议冻结口径 ===")
    print(json.dumps(PROTOCOL, ensure_ascii=False, indent=2))
    print(f"protocol_fingerprint: sha256:{fp[:16]}...")

    with open(os.path.join(args.data_dir, PROTOCOL["data"]["classes"]), encoding="utf-8") as f:
        class_names = [x.strip() for x in f.read().strip().splitlines() if x.strip()]
    num_labels = len(class_names)
    assert num_labels == 10, f"类别数异常: {num_labels}"

    train_texts, train_labels = load_split(
        os.path.join(args.data_dir, PROTOCOL["data"]["train"]))
    dev_texts, dev_labels = load_split(
        os.path.join(args.data_dir, PROTOCOL["data"]["dev"]))
    print(f"train {len(train_texts)} / dev {len(dev_texts)} / {num_labels} classes")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_dir)
    print("tokenizing (padding to max_length)...")
    train_ds = build_dataset(tokenizer, train_texts, train_labels, PROTOCOL["seq_len"])
    dev_ds = build_dataset(tokenizer, dev_texts, dev_labels, PROTOCOL["seq_len"])
    print("tokenize done.")

    lrs = [args.lr] if args.lr else PROTOCOL["lr_grid"]
    results = [train_one_lr(lr, args, tokenizer, train_ds, dev_ds,
                            num_labels, device, fp) for lr in lrs]

    summary_path = os.path.join(args.out_dir, "grid_summary.json")
    summary = {
        "protocol_fingerprint": f"sha256:{fp}",
        "seed": PROTOCOL["seed_main"],
        "results": results,
    }
    if len(results) == len(PROTOCOL["lr_grid"]):
        best = max(results, key=lambda r: r["best_dev_f1"])
        summary["selected_lr"] = best["lr"]
        summary["selected_dev_f1"] = best["best_dev_f1"]
        print("\n===== B2 网格结论 =====")
        for r in results:
            print(f"lr {r['lr']:g}: best dev macro-F1 {r['best_dev_f1']:.6f}")
        print(f"→ 主对照模型: lr {best['lr']:g} "
              f"(dev macro-F1 {best['best_dev_f1']:.6f}), best.pt 已保存")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"summary 已写: {summary_path}")


if __name__ == "__main__":
    main()
