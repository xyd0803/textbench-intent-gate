"""L2 v2 · P3 句式槽位搭配守卫（v3 打磨项）。

职责：
1. 按句法角色约束类目别名：state（现象/状态）、action（动作/任务）、entity（实体/名词短语）；
   句式模板用 {alias} / {alias_act} / {alias_evt} 显式声明所需角色，杜绝「该有效期了」
   「赶紧库存低于安全线一下」「最近老管廊」这类角色错配。
2. 渲染后搭配守卫：相邻重复子串、已填槽位两两 ≥2 字词面重叠、标点异常；
   违规一律隔离重抽，不放宽标签一致性与三道门禁。
3. audit_rows：对已生成批次做量化搭配审计，供 r1 / r2 对照验收。

边界：仅约束表达自然度与槽位搭配，不参与标签裁决；类目/风险/簇键仍由引擎外部锁定。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# 8 类 67 组契约别名的句法角色（与 workorder_classes.yaml 逐组一一对应）
ALIAS_ROLES_BY_CLASS: dict[str, dict[str, list[str]]] = {
    "EQ_REPAIR": {
        "state": ["异响", "发烫", "过热", "温升超限", "漏油", "油压掉", "卡死", "停机",
                  "主轴抖动", "轴承响", "发闷", "报警停机"],
        "action": [], "entity": [],
    },
    "QUAL_DEFECT": {
        "state": ["尺寸超差", "外观不良", "毛刺", "划伤", "批次不良", "抽检不合格", "报废",
                  "返工", "裂纹", "色差", "装配不到位"],
        "action": [], "entity": [],
    },
    "PROC_ANOMALY": {
        "state": ["炉温偏高", "曲线偏离", "节拍变慢", "配方偏差", "压力波动", "流量不足",
                  "超上限", "参数漂移"],
        "action": [], "entity": [],
    },
    "SAFETY_HAZARD": {
        "state": ["联锁被短接", "急停失效", "有焦味", "漏电", "安全门未关", "光栅遮挡",
                  "气体泄漏", "冒烟"],
        "action": [], "entity": [],
    },
    "MAINT_ROUTINE": {
        "state": [],
        "action": ["润滑", "点检", "保养", "清洁", "滤网更换", "定期巡检", "紧固螺栓"],
        "entity": ["周计划"],
    },
    "SPARE_CONSUMABLE": {
        "state": ["库存低于安全线"],
        "action": ["申领", "领用", "耗材补给", "备件申请", "补充密封件"],
        "entity": [],
    },
    "METROLOGY": {
        "state": ["量具到期", "有效期"],
        "action": ["送检", "校准", "检定", "标定", "扭矩复核"],
        "entity": [],
    },
    "FACILITY_UTILITY": {
        "state": ["照明回路跳闸", "车间停水", "暖通异常"],
        "action": [],
        "entity": ["空压机压力", "配电柜", "冷却塔", "管廊"],
    },
}

# 合法叠词 / 设备占位符白名单（不算搭配错误）
REPEAT_WHITELIST = {"X", "XX", "XXXX", "跑着", "看着", "听着", "记了", "查了", "点检"}
ROLE_SLOTS = {"alias": "state", "alias_state": "state",
              "alias_act": "action", "alias_evt": "entity"}
# 参与词面重叠检查的槽位（time/action 等通用短语不参与，避免误伤）
OVERLAP_SLOTS = ("device", "part", "batch", "param", "alias", "alias_act", "alias_evt")


def verify_role_coverage(classes: dict[str, Any]) -> None:
    """角色表与类目契约必须逐组一致，否则 fail-closed。"""
    for c in classes["classes"]:
        cid = c["id"]
        role_map = ALIAS_ROLES_BY_CLASS.get(cid)
        if role_map is None:
            raise RuntimeError(f"别名角色表缺少类目 {cid} fail-closed")
        declared = set(role_map["state"]) | set(role_map["action"]) | set(role_map["entity"])
        expected = set(c["aliases"])
        if declared != expected:
            raise RuntimeError(
                f"别名角色表与契约不一致 fail-closed: {cid} "
                f"missing={sorted(expected - declared)} extra={sorted(declared - expected)}"
            )


def alias_pool(cid: str, role: str) -> list[str]:
    return ALIAS_ROLES_BY_CLASS[cid][role]


def adjacent_repeats(text: str) -> list[str]:
    """检测相邻重复子串（2–6 字），排除设备占位符与合法叠词。"""
    hits: list[str] = []
    for n in range(2, 7):
        for i in range(len(text) - 2 * n + 1):
            chunk = text[i:i + n]
            if chunk == text[i + n:i + 2 * n] and chunk not in REPEAT_WHITELIST:
                if set(chunk) <= {"X"}:
                    continue
                hits.append(chunk)
    return sorted(set(hits))


def _common_substrings(a: str, b: str, min_len: int = 2) -> list[str]:
    out = set()
    for n in range(min_len, min(len(a), len(b)) + 1):
        for i in range(len(a) - n + 1):
            sub = a[i:i + n]
            if sub in b and not set(sub) <= {"X", " ", "号", "线", "批", "次"}:
                out.add(sub)
    return sorted(out)


def slot_overlaps(filled: dict[str, str]) -> list[str]:
    """已填槽位两两词面重叠（≥2 字），重点拦截 part/param/alias 撞词。"""
    hits: list[str] = []
    present = [(k, filled[k]) for k in OVERLAP_SLOTS if filled.get(k)]
    for i, (k1, v1) in enumerate(present):
        for k2, v2 in present[i + 1:]:
            for sub in _common_substrings(v1, v2):
                hits.append(f"{k1}↔{k2}:{sub}")
    return hits


def collocation_errors(text: str, filled: dict[str, str], cid: str | None = None,
                       classes: dict[str, Any] | None = None) -> list[str]:
    """单条渲染结果的搭配校验；返回空列表表示通过。"""
    errs: list[str] = []
    reps = adjacent_repeats(text)
    if reps:
        errs.append("相邻重复:" + ",".join(reps))
    overlaps = slot_overlaps(filled)
    if overlaps:
        errs.append("槽位重叠:" + ",".join(overlaps))
    if re.search(r"[，、：；]{2,}|^[，、：；]|[，、：；]$", text):
        errs.append("标点异常")
    if cid and classes:
        verify_role_coverage(classes)
        expected = set(classes["classes"][[c["id"] for c in classes["classes"]].index(cid)]["aliases"])
        for slot, role in ROLE_SLOTS.items():
            if filled.get(slot) and filled[slot] not in alias_pool(cid, role):
                errs.append(f"角色错配:{slot}={filled[slot]} 非{role}")
        # 每个 ID 句至少含一个契约别名；角色槽已保证，此处兜底
        if not any(a in text for a in expected):
            errs.append("未命中本类别名")
    return sorted(set(errs))


# 句法位置角色约束：动作槽只允许 action；谓语/状态槽只允许 state
VERB_SLOT_TEMPLATES = ("该{a}了", "得{a}一回", "安排{a}", "先{a}吧", "赶紧{a}一下",
                       "拿去{a}吧", "要{a}", "去{a}", "尽快{a}", "做{a}",
                       "{a}了一遍", "把{device}{a}搞定")
PREDICATE_SLOT_TEMPLATES = ("有点{a}", "老{a}", "又{a}了", "听着{a}", "看着{a}",
                            "好像{a}", "那边{a}了")


def audit_rows(rows: list[dict[str, Any]], classes: dict[str, Any]) -> dict[str, Any]:
    """对已生成批次做只读搭配审计（不改动数据），用于 r1 / r2 量化对照。"""
    verify_role_coverage(classes)
    by_class = {c["id"]: c for c in classes["classes"]}
    role_alias: dict[str, dict[str, str]] = {
        cid: {a: role for role, words in rmap.items() for a in words}
        for cid, rmap in ALIAS_ROLES_BY_CLASS.items()
    }
    repeat_items: list[dict[str, str]] = []
    role_mismatch: list[dict[str, str]] = []
    for r in rows:
        if r["tier"] != "id":
            continue
        cid = r["label_id"]
        text = r["text"]
        reps = adjacent_repeats(text)
        if reps:
            repeat_items.append({"uid": r["uid"], "template_id": r["template_id"],
                                 "hits": ",".join(reps), "text": text})
        for alias in by_class[cid]["aliases"]:
            role = role_alias[cid][alias]
            a = re.escape(alias)
            bad = []
            if role != "action":
                bad += [t.format(device=r"[^，。]{0,20}", a=a)
                        for t in VERB_SLOT_TEMPLATES]
            if role != "state":
                bad += [t.format(a=a) for t in PREDICATE_SLOT_TEMPLATES]
            for pat in bad:
                if re.search(pat, text):
                    role_mismatch.append({"uid": r["uid"], "template_id": r["template_id"],
                                          "alias": alias, "role": role,
                                          "pattern": pat, "text": text})
                    break
    return {
        "id_rows": sum(1 for r in rows if r["tier"] == "id"),
        "adjacent_repeat_items": len(repeat_items),
        "role_mismatch_items": len(role_mismatch),
        "total_flagged": len({x["uid"] for x in repeat_items} | {x["uid"] for x in role_mismatch}),
        "repeat_examples": repeat_items[:8],
        "role_examples": role_mismatch[:8],
        "role_distribution": dict(Counter(
            role for cid, rmap in ALIAS_ROLES_BY_CLASS.items()
            for role, words in rmap.items() for _ in words
        )),
    }
