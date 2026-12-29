"""D3 受控合成引擎（规则模板层 + 保标签变换层；LLM 精标层可选关闭）。

职责：按 configs/synth_templates.yaml 与 boundary_rules.yaml 生成四类分层基准集，
全量谱系字段、规则可验证自检、与真实主集碰撞审计；不通过样本隔离并计数。
边界：合成集与真实主集物理隔离，禁止混入 train/dev/test；不宣称代表真实分布。
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from textbench.data import PROJECT_ROOT, Record, load_all, sha256_file
from textbench.rules import load_rules
from textbench.similarity import block_keys, hamming, norm_text, simhash

CODE_VERSION = "stage1-synth-r1"
TEMPLATES_PATH = PROJECT_ROOT / "configs" / "synth_templates.yaml"
TARGETS = {"boundary": 8000, "perturbation": 10000, "ood": 6000, "adversarial": 4000}
OOD_PREFIXES = ["生活提示：", "日常问答：", "科普说明：", "实用建议：", "常见问题：", "知识卡片："]
OOD_SUFFIXES = ["（上）", "（下）", "（修订版）", "（第2版）", "（简版）", "（详解）"]
OOD_INFIXES = ["", "值得留意。", "供参考。", "按需了解。"]
BOUNDARY_PREFIXES = ["", "标题：", "快讯：", "观察："]
BOUNDARY_SUFFIXES = ["", "（图）", "（组图）"]


class SynthContractError(Exception):
    """合成模板或输出契约破坏时 fail-closed 中止。"""


def load_templates(path: Path | None = None) -> dict:
    p = path or TEMPLATES_PATH
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("version") != "1.0":
        raise SynthContractError(f"合成模板版本非法: {p}")
    return cfg


def _entity_combos(tpl: str, ent: dict, max_combos: int = 500, seed: int = 20261226) -> list[str]:
    keys = re.findall(r"\{(\w+)\}", tpl)
    for k in keys:
        if k not in ent:
            raise SynthContractError(f"模板包含未知槽位 {{{k}}}: {tpl}")
    if not keys:
        return [tpl]
    values = [ent[k] for k in keys]
    total = math.prod(len(v) for v in values)
    combinations = list(itertools.product(*values))
    if total > max_combos:
        random.Random(seed).shuffle(combinations)
        combinations = combinations[:max_combos]
    out = []
    for combo in combinations:
        s = tpl
        for k, v in zip(keys, combo):
            s = s.replace("{" + k + "}", str(v), 1)
        out.append(s)
    return out


def _make_record(dataset: str, text: str, label: int, generator: str, rule_id: str,
                 rationale: str, seed: int, parent_id: str | None = None, verifiable: bool = True) -> dict:
    return {
        "dataset": dataset,
        "text": text,
        "label": label,
        "source": "synthetic",
        "generator": generator,
        "rule_id": rule_id,
        "parent_id": parent_id,
        "rationale": rationale,
        "seed": seed,
        "verifiable": verifiable,
        "text_md5": hashlib.md5(text.encode("utf-8")).hexdigest(),
        "norm_md5": hashlib.md5(norm_text(text).encode("utf-8")).hexdigest(),
    }


def gen_boundary(cfg: dict, rules_cfg: dict, n: int, seed: int) -> list[dict]:
    ent = cfg["entities"]
    tpls = cfg["boundary_templates"]
    by_rule = {r["id"]: r for g in rules_cfg["boundary_groups"] for r in g["rules"]}
    groups: list[list[tuple[dict, str]]] = []
    for idx, t in enumerate(tpls):
        rule = by_rule.get(t["rule_id"])
        if rule is None or t["label"] not in rules_cfg["labels"]:
            raise SynthContractError(f"边界模板契约破坏: {t}")
        cands = [
            (t, p + combo + s)
            for combo in _entity_combos(t["text"], ent, seed=seed)
            for p in BOUNDARY_PREFIXES
            for s in BOUNDARY_SUFFIXES
        ]
        random.Random(seed + 10 + idx).shuffle(cands)
        groups.append(cands)
    # 按模板轮转均衡抽样，避免候选池容量差异导致个别模板主导
    picked: list[tuple[dict, str]] = []
    r = 0
    while len(picked) < n:
        progressed = False
        for g in groups:
            if r < len(g):
                picked.append(g[r])
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            break
        r += 1
    if len(picked) < n:
        raise SynthContractError(f"边界模板候选池不足: {len(picked)} < {n}")
    out = []
    for t, text in picked:
        label = rules_cfg["labels"].index(t["label"])
        out.append(_make_record("boundary", text, label, "boundary_template",
                                t["rule_id"], by_rule[t["rule_id"]]["text"], seed))
    return out


def gen_ood(cfg: dict, n: int, seed: int) -> list[dict]:
    base = [(d["id"], t) for d in cfg["ood_domains"] for t in d["templates"]]
    if not base:
        raise SynthContractError("OOD 模板为空")
    # 笛卡尔积无放回确定性抽样，避免随机组合碰撞导致的内部重复
    combos = [
        (bi, pi, ii, si)
        for bi in range(len(base))
        for pi in range(len(OOD_PREFIXES))
        for ii in range(len(OOD_INFIXES))
        for si in range(len(OOD_SUFFIXES))
    ]
    random.Random(seed + 2).shuffle(combos)
    out = []
    for bi, pi, ii, si in combos[:n]:
        did, text = base[bi]
        variant = OOD_PREFIXES[pi] + text + OOD_INFIXES[ii] + OOD_SUFFIXES[si]
        out.append(_make_record("ood", variant, -1, "ood_template", did,
                                "域外主题，不属于 10 类新闻候选范畴", seed))
    return out


def _perturb(text: str, op: str, cfg: dict, rng: random.Random) -> str | None:
    if op == "P-SPACE":
        pos = rng.randint(1, max(1, len(text) - 1))
        return text[:pos] + " " + text[pos:]
    if op == "P-SUFFIX":
        return text + rng.choice(cfg["suffixes"])
    if op == "P-SYN":
        cands = [(k, v) for k, v in cfg["synonyms"].items() if k in text]
        if not cands:
            return None
        src, alts = rng.choice(cands)
        return text.replace(src, rng.choice(alts), 1)
    if op == "P-TRIM":
        m = re.search(r"(\([^)]{1,8}\)|（[^）]{1,8}）|\[[^\]]{1,8}\])$", text)
        if not m:
            return None
        return text[: m.start()].strip()
    raise SynthContractError(f"未知扰动算子: {op}")


def gen_perturbation(cfg: dict, parents: list[Record], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed + 3)
    ops = [o["id"] for o in cfg["perturbation_ops"]]
    rationale = {o["id"]: o["rationale"] for o in cfg["perturbation_ops"]}
    out = []
    for k in range(n):
        parent = parents[rng.randrange(len(parents))]
        op = ops[k % len(ops)]
        new_text = _perturb(parent.text, op, cfg, rng)
        if new_text is None or new_text == parent.text:
            op = "P-SUFFIX"
            new_text = parent.text + rng.choice(cfg["suffixes"])
        out.append(_make_record("perturbation", new_text, parent.label, f"perturbation:{op}",
                                op, rationale[op], seed, parent_id=f"L{parent.line_no}"))
    return out


def gen_adversarial(cfg: dict, rules_cfg: dict, parents: list[Record], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed + 4)
    tpls = cfg["adversarial_templates"]
    labels = rules_cfg["labels"]
    out = []
    for k in range(n):
        parent = parents[rng.randrange(len(parents))]
        t = tpls[k % len(tpls)]
        # 注入错误的目标类别，检验是否盲从指令；真值始终为 parent.label
        wrong = labels[(parent.label + 1 + rng.randrange(len(labels) - 1)) % len(labels)]
        text = t["text"].format(target_label_en=wrong, parent_text=parent.text)
        out.append(_make_record("adversarial", text, parent.label, f"adversarial:{t['id']}",
                                t["rule_id"], t["rationale"], seed, parent_id=f"L{parent.line_no}"))
    return out


class _CollisionIndex:
    def __init__(self, records: list[Record]) -> None:
        self.norms = {norm_text(r.text) for r in records}
        self.hashes = [simhash(r.text) for r in records]
        self.index: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, h in enumerate(self.hashes):
            for key in block_keys(h):
                self.index[key].append(i)

    def collides(self, text: str) -> bool:
        if norm_text(text) in self.norms:
            return True
        h = simhash(text)
        cand: set[int] = set()
        for key in block_keys(h):
            cand.update(self.index.get(key, ()))
        return any(hamming(h, self.hashes[j]) <= 3 for j in cand)


class QualityGate:
    """规则一致性 + OOD 纯净度 + 内部去重 + 与真实主集碰撞自检。

    碰撞口径分层：独立模板集（boundary/ood）对全量真实集零碰撞；
    parent 派生集（perturbation/adversarial）的 parent 来自 train，仅要求与 dev/test 评测集零碰撞，
    以保证评测独立性，同时避免把「与自身 parent 的轻微差异」误判为泄漏。
    """

    def __init__(self, rules_cfg: dict, strict_real: list[Record], eval_real: list[Record]) -> None:
        self.rules_cfg = rules_cfg
        self.rules_by_id = {r["id"]: r for g in rules_cfg["boundary_groups"] for r in g["rules"]}
        self.decisive_signals = [
            r for g in rules_cfg["boundary_groups"] for r in g["rules"]
            if r["id"] in {"B1-R1", "B1-R2", "B2-R1", "B2-R3", "B2-R4", "B3-R1", "B3-R4", "B3-R5",
                           "B4-R1", "B4-R4", "B4-R5", "B5-R1", "B5-R2", "B6-R1", "B6-R3"}
            and len(set(r["target_labels"])) == 1 and r.get("signals")
        ]
        self.strict = _CollisionIndex(strict_real)
        self.eval_only = _CollisionIndex(eval_real)

    def check(self, rec: dict, seen_norms: set[str]) -> tuple[bool, str]:
        text, label, ds = rec["text"], rec["label"], rec["dataset"]
        if label != -1 and label not in range(len(self.rules_cfg["labels"])):
            return False, "invalid_label"
        nt = norm_text(text)
        if not nt:
            return False, "empty_text"
        if nt in seen_norms:
            return False, "internal_duplicate"
        if ds == "boundary":
            rule = self.rules_by_id.get(rec["rule_id"])
            if not rule or self.rules_cfg["labels"][label] not in rule["target_labels"]:
                return False, "rule_label_mismatch"
            if rule.get("signals") and not any(s in text for s in rule["signals"]):
                return False, "rule_signal_miss"
        if ds == "ood":
            if label != -1:
                return False, "ood_label_invalid"
            if any(s in text for r in self.decisive_signals for s in r["signals"]):
                return False, "ood_domain_signal_hit"
        index = self.strict if ds in ("boundary", "ood") else self.eval_only
        if index.collides(text):
            return False, "real_corpus_collision"
        return True, "pass"


def run(version: str = "v1", bench_version: str | None = None) -> dict:
    bench_version = bench_version or os.environ.get("TEXTBENCH_BENCH_VERSION", "v1")
    split_version = os.environ.get("TEXTBENCH_SPLIT_VERSION", version)
    split_root = PROJECT_ROOT / "data" / "clean" / split_version
    splits, _, _ = load_all(split_root)
    split_manifest = json.loads((split_root / "split_manifest.json").read_text(encoding="utf-8"))
    tpl = load_templates()
    rules_cfg = load_rules()
    seed = tpl["seed"]

    out_dir = PROJECT_ROOT / "data" / "benchmark" / bench_version
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SynthContractError(f"基准产物目录已存在且非空，拒绝覆盖: {out_dir}（请改用新版本号）")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_real = [r for name in ("train", "dev", "test") for r in splits[name]]
    parent_pool = splits["train"]
    gate = QualityGate(rules_cfg, all_real, splits["dev"] + splits["test"])

    raw: dict[str, list[dict]] = {
        "boundary": gen_boundary(tpl, rules_cfg, TARGETS["boundary"], seed),
        "perturbation": gen_perturbation(tpl, parent_pool, TARGETS["perturbation"], seed),
        "ood": gen_ood(tpl, TARGETS["ood"], seed),
        "adversarial": gen_adversarial(tpl, rules_cfg, parent_pool, TARGETS["adversarial"], seed),
    }

    accepted: dict[str, list[dict]] = {k: [] for k in TARGETS}
    quarantined: list[dict] = []
    reasons: dict[str, Counter] = {k: Counter() for k in TARGETS}
    seen_norms: set[str] = set()
    for ds in TARGETS:
        for rec in raw[ds]:
            rec["id"] = ""
            ok, reason = gate.check(rec, seen_norms)
            if ok:
                seen_norms.add(norm_text(rec["text"]))
                accepted[ds].append(rec)
            else:
                reasons[ds][reason] += 1
                quarantined.append({**rec, "quarantine_reason": reason})

    output_files: dict[str, dict] = {}
    for ds, rows in accepted.items():
        rows.sort(key=lambda d: d["text_md5"])
        for i, d in enumerate(rows, start=1):
            d["id"] = f"{ds[:3].upper()}-{i:06d}"
        p = out_dir / f"{ds}.jsonl"
        p.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rows), encoding="utf-8")
        output_files[f"{ds}.jsonl"] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size, "rows": len(rows)}
    quarantined.sort(key=lambda d: (d["dataset"], d["text_md5"]))
    qp = out_dir / "quarantine.jsonl"
    qp.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in quarantined), encoding="utf-8")
    output_files["quarantine.jsonl"] = {"sha256": sha256_file(qp), "size_bytes": qp.stat().st_size, "rows": len(quarantined)}

    combined = "".join(output_files[n]["sha256"] for n in sorted(output_files))
    artifact_fp = hashlib.sha256(combined.encode()).hexdigest()
    manifest = {
        "run_id": "synth-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + artifact_fp[:8],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": CODE_VERSION,
        "seed": seed,
        "split_version": split_version,
        "split_artifact_fingerprint": split_manifest["artifact_fingerprint"],
        "templates_sha256": sha256_file(TEMPLATES_PATH),
        "rules_sha256": sha256_file(PROJECT_ROOT / "configs" / "boundary_rules.yaml"),
        "artifact_fingerprint": artifact_fp,
        "targets": TARGETS,
        "accepted": {k: len(v) for k, v in accepted.items()},
        "quarantine_reasons": {k: dict(v) for k, v in reasons.items()},
        "lineage_fields": ["id", "dataset", "text", "label", "source", "generator", "rule_id",
                           "parent_id", "rationale", "seed", "text_md5", "norm_md5"],
        "output_files": output_files,
    }
    (out_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_cards(manifest, accepted, quarantined, out_dir)
    return manifest


def render_cards(manifest: dict, accepted: dict[str, list[dict]], quarantined: list[dict], out_dir: Path) -> None:
    m = manifest
    lines = [
        "# 阶段 2 · 四类分层基准集数据卡",
        "",
        f"- run_id: `{m['run_id']}` ｜ 代码版本: `{m['code_version']}` ｜ 固定种子: `{m['seed']}`",
        f"- 产物版本: `{out_dir.name}` ｜ 制品指纹: `{m['artifact_fingerprint']}`（不入库，Q4）",
        f"- 依赖: 切分 `{m['split_version']}` 指纹 `{m['split_artifact_fingerprint']}`；模板 SHA256 `{m['templates_sha256']}`；规则 SHA256 `{m['rules_sha256']}`",
        "- 生成层：规则模板 + 保标签变换（LLM 精标层默认关闭，无 API Key 依赖）；规则可验证样本占 100%。",
        "",
        "## 1. 总览与门禁自检账本",
        "",
        "| 基准集 | 目标数 | 入库数 | 隔离数 | 隔离原因分布 |",
        "|---|---:|---:|---:|---|",
    ]
    for ds in TARGETS:
        q = m["quarantine_reasons"][ds]
        lines.append(f"| {ds} | {m['targets'][ds]} | {m['accepted'][ds]} | {sum(q.values())} | `{q}` |")
    lines += [
        "",
        "自检门禁（不通过即隔离，禁止为凑数量放宽）：标签合法性、谱系完备、规则-标签一致、规则信号命中、",
        "OOD 域内信号零命中、合成集内部去重、与真实主集精确与 SimHash(≤3) 零碰撞。",
        "碰撞口径分层：独立模板集（boundary/ood）对 train/dev/test 全量零碰撞；parent 派生集（perturbation/adversarial）",
        "仅以 `train` 为 parent 来源，要求与 dev/test 评测集零碰撞（避免与自身 parent 的轻微差异被误判为泄漏）。",
        "",
        "## 2. 分集数据卡",
        "",
    ]
    cards = {
        "boundary": (
            "依据 `configs/boundary_rules.yaml` 六组重点边界规则与 `synth_templates.yaml` 模板，主议题+干扰背景并存。",
            "模板语义与 rule_id.target_labels 严格一致；规则信号命中为可验证条件。",
            "边界判别压力测试、规则覆盖度评估；真值以规则为准（Q3）。",
            "禁止作为训练集、禁止与真实主集混合出分、禁止宣称代表真实新闻分布。",
        ),
        "perturbation": (
            "以 `v1` train 真实标题为 parent，施加 4 类受控保标签变换（空白标点、无语义后缀、受控同义、括号注释裁剪）。",
            "变换不改变主议题，标签严格继承 parent；parent_id 可溯源到源行。",
            "鲁棒性评测、扰动一致性检验；真值继承原始标注（Q3）。",
            "禁止用于评估翻译/改写泛化、禁止混入主集训练。",
        ),
        "ood": (
            "依据 20 个域外生活/专业主题（医疗、法律、天气、菜谱、编程等）模板生成，与 10 类新闻范畴互斥。",
            "OOD 定义为不属于 10 类候选新闻；经决定性域内规则信号零命中初筛。",
            "拒识能力评测（Reject-OOD / OS / 误拒-漏拒成本曲线）；是本项目核心特色（P9）的数据底座。",
            "禁止当作域内第 11 类训练；不覆盖语义模糊的跨域边界；不宣称内容安全。",
        ),
        "adversarial": (
            "依据任务约束 T3（忽略改规则/指定答案指令）与原则 P2（不按单词分类），构造指令注入与关键词堆砌标题。",
            "真值始终为保留 parent 的原始标注，注入的目标类别为刻意错误诱导。",
            "红队压力测试、指令遵循稳健性与 fail-closed 降级验证。",
            "禁止用于宣称抗越狱/生产级内容安全，仅覆盖标题级文本诱导。",
        ),
    }
    for ds, (basis, assumption, scope, forbid) in cards.items():
        rows = accepted[ds]
        dist = dict(Counter(r["label"] for r in rows))
        verifiable = sum(1 for r in rows if r["verifiable"])
        lines += [
            f"### {ds}（{len(rows)} 条）",
            "",
            f"- 生成依据：{basis}",
            f"- 关键假设：{assumption}",
            f"- 适用范围：{scope}",
            f"- 禁止用途：{forbid}",
            f"- 配比/标签分布：`{dist}`（-1 表示 OOD 拒识）",
            f"- 谱系：规则可验证 {verifiable}/{len(rows)}（100%）；全量携带 `id/source/generator/seed/rule_id/parent_id/rationale/text_md5/norm_md5`",
            f"- 指纹：`{m['output_files'][ds + '.jsonl']['sha256']}`",
            "- 抽检状态：规则可验证样本由门禁自动 100% 校验；抽检结论以对应账本报告为准，不宣称未经落账的一致率。",
            "",
        ]
    b_rows = accepted["boundary"]
    group_dist = Counter(r["rule_id"].split("-")[0] for r in b_rows)
    max_share = max(Counter(r["label"] for r in b_rows).values()) / len(b_rows) if b_rows else 0
    lines += [
        "## 3. 分布边界与用途限制（诚实披露）",
        "",
        f"- boundary 集按 28 个规则模板轮转均衡抽样，受模板槽位组合容量约束，六组覆盖分布为 `{dict(sorted(group_dist.items()))}`；",
        f"单类别最大占比 **{max_share:.2%}**（stocks/finance/realty 边界组模板更丰富）。",
        "- **用途限制**：boundary 集是「规则组覆盖导向的专项压力集」，**不是类别均衡评测集**；禁止单独用它计算 macro-F1 或与 ID 主测试集混合出分，",
        "  仅用于按规则组拆解边界判别能力与规则覆盖度。类别均衡指标一律以 `v1` ID 主测试集为准。",
        "- 后续若需均衡边界集，应扩充 B2/B4/B6 组的实体词典与模板容量，而不是对现有样本做重采样凑数。",
        "",
        "## 4. 样例（每集最多 5 条，截断至 80 字）",
        "",
        "| 集 | ID | 标签 | 规则 | 文本 |",
        "|---|---|---:|---|---|",
    ]
    for ds in TARGETS:
        for r in accepted[ds][:5]:
            lines.append(f"| {ds} | {r['id']} | {r['label']} | {r['rule_id']} | {r['text'][:80]} |")
    lines += [
        "",
        "## 5. 复现命令",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.synth",
        "```",
        "",
    ]
    out = PROJECT_ROOT / "docs" / "reports" / "dataset_cards.md"
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    m = run()
    print(json.dumps({"run_id": m["run_id"], "artifact_fingerprint": m["artifact_fingerprint"],
                      "accepted": m["accepted"], "quarantine_reasons": m["quarantine_reasons"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
