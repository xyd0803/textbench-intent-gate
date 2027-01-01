# -*- coding: utf-8 -*-
"""BERT 同口径对照 · B3 云端推理打分脚本。

职责单一：加载 B2 网格选出的 best.pt，对 test 与四压力集做逐条推理，
输出 probs_max / y_pred / y_true 三列对齐数据，回传本地做 McNemar、
bootstrap、ECE 校准与路由对照（bert_compare.py，本地跑）。

协议对齐：seq_len / batch 与 B1 冻结训练协议一致（38 / 256）；
本脚本 SHA256 记录为 infer_fingerprint，训练协议指纹从 checkpoint 读取留账。

云端用法（B2 完成后）：
    python bert_infer.py --data-dir /workspace --model-dir /workspace/bert-base-chinese \
        --runs-dir /workspace/bert_runs --ckpt /workspace/bert_runs/lr5.0e-5/best.pt \
        --out /workspace/bert_preds.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import BertForSequenceClassification, BertTokenizerFast

BATCH = 256          # 与 B1 协议一致
SEQ_LEN = 38         # 与 B1 协议一致
NUM_LABELS = 10
OOD_SPLITS = ("ood", "boundary", "perturbation", "adversarial")


def lr_tag(lr: float) -> str:
    return f"lr{lr:.1e}".replace("e-0", "e-").replace("e+0", "e+")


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


def load_jsonl(path: str):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            texts.append(r["text"])
            labels.append(int(r["label"]))
    return texts, labels


def infer(model, tokenizer, texts, device):
    probs_max, preds = [], []
    n = len(texts)
    for i in range(0, n, BATCH):
        enc = tokenizer(
            texts[i : i + BATCH],
            truncation=True,
            max_length=SEQ_LEN,
            padding="max_length",
            return_tensors="pt",
        )
        with torch.no_grad():
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
        probs = torch.softmax(out.logits, dim=-1)
        pmax, pred = probs.max(dim=-1)
        probs_max.extend(pmax.cpu().tolist())
        preds.extend(pred.cpu().tolist())
        if (i // BATCH) % 20 == 0:
            print(f"  {i}/{n}", flush=True)
    return probs_max, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace")
    ap.add_argument("--model-dir", default="/workspace/bert-base-chinese")
    ap.add_argument("--runs-dir", default="/workspace/bert_runs")
    ap.add_argument("--ckpt", required=True, help="B2 选型的 best.pt 路径")
    ap.add_argument(
        "--splits", nargs="+",
        default=["test", *OOD_SPLITS],
        choices=["dev", "test", *OOD_SPLITS],
        help="要推理的评测集；B4 校准补推 dev 用 --splits dev",
    )
    ap.add_argument("--out", default="/workspace/bert_preds.json")
    args = ap.parse_args()

    device = torch.device("cuda")

    ckpt_path = args.ckpt
    if not os.path.isfile(ckpt_path):
        sys.exit(f"ERROR: checkpoint 不存在: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_lr, ck_epoch = ck.get("lr"), ck.get("epoch")
    ck_dev = ck.get("dev_f1_macro")
    train_fp = ck.get("protocol_fingerprint")
    print(f"[ckpt] {ckpt_path}")
    print(f"[ckpt] lr={ck_lr} epoch={ck_epoch} dev_f1={ck_dev}")
    print(f"[ckpt] train_protocol_fingerprint={str(train_fp)[:16]}...")

    infer_fp = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    print(f"infer_fingerprint: sha256:{infer_fp[:16]}...")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_dir)
    model = BertForSequenceClassification.from_pretrained(
        args.model_dir, num_labels=NUM_LABELS
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    want = set(args.splits)
    splits = {}
    if "dev" in want:
        texts, labels = load_split(os.path.join(args.data_dir, "clean_v1/dev.txt"))
        splits["dev"] = (texts, labels)
    if "test" in want:
        texts, labels = load_split(os.path.join(args.data_dir, "clean_v1/test.txt"))
        splits["test"] = (texts, labels)
    for name in OOD_SPLITS:
        if name not in want:
            continue
        texts, labels = load_jsonl(
            os.path.join(args.data_dir, "benchmark_v5", f"{name}.jsonl")
        )
        splits[name] = (texts, labels)
    if not splits:
        sys.exit("ERROR: --splits 为空")

    tiers = {"y_true": {}, "y_pred": {}, "probs_max": {}}
    for name, (texts, labels) in splits.items():
        print(f"[infer] {name}: {len(texts)} rows")
        probs_max, preds = infer(model, tokenizer, texts, device)
        tiers["y_true"][name] = labels
        tiers["y_pred"][name] = preds
        tiers["probs_max"][name] = [round(float(p), 6) for p in probs_max]

        if name == "ood":
            arr = np.array(probs_max)
            q = np.percentile(arr, [25, 50, 75, 90])
            print(
                f"[粗报] ood: p_max mean={arr.mean():.4f} "
                f"p25={q[0]:.4f} p50={q[1]:.4f} p75={q[2]:.4f} p90={q[3]:.4f} "
                f"低置信(<0.5)占比={(arr < 0.5).mean():.4f}"
            )
        else:
            acc = accuracy_score(labels, preds)
            f1m = f1_score(labels, preds, average="macro")
            print(f"[粗报] {name}: acc={acc:.6f} macro-F1={f1m:.6f}")

    out = {
        "run_id": f"bert-infer-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
        "code_version": "bert-infer-r1",
        "infer_fingerprint": f"sha256:{infer_fp}",
        "train_protocol_fingerprint": train_fp,
        "ckpt": {
            "path": os.path.basename(ckpt_path),
            "lr": ck_lr,
            "epoch": ck_epoch,
            "dev_f1_macro": ck_dev,
        },
        "selected_lr": ck_lr,
        "split_version": "v1",
        "seq_len": SEQ_LEN,
        "batch": BATCH,
        "tiers": {"bert": tiers},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"已写 {args.out}")


if __name__ == "__main__":
    main()
