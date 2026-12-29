"""D2 防泄漏切分逻辑测试：簇级原子性、冲突隔离、超大簇隔离、确定性。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textbench.data import Record
from textbench.split import assign_clusters, build_clusters, config_fingerprint, config_of
from textbench.similarity import hamming, norm_text


def _flat(rows: list[tuple[str, int, int]]) -> list[tuple[int, str, Record]]:
    """(text, label, line_no) -> train 扁平记录；source_rank 全为 0。"""
    return [(0, "train", Record(t, l, n)) for t, l, n in rows]


def test_cluster_groups_exact_and_near_duplicates():
    rows = [
        ("基金分红公告", 0, 1),
        ("基金分红公告", 0, 2),              # 精确重复
        ("基金 分红公告", 0, 3),             # 去空白后精确等价
        ("大众软件：新手玩家《云之遥》全攻略(3)", 8, 4),
        ("大众软件：新手玩家《云之遥》全攻略(5)", 8, 5),  # SimHash 近似
        ("高校公布体育专业招生要求", 3, 6),
    ]
    flat = _flat(rows)
    clusters = build_clusters(flat)
    assert len(clusters) == 3
    assert norm_text(flat[0][2].text) == norm_text(flat[2][2].text)
    assert sorted(len(v) for v in clusters.values()) == [1, 2, 3]


def test_label_conflict_cluster_is_quarantined():
    rows = [
        ("国家适当提高今年稻谷最低收购价格", 6, 1),
        ("国家适当提高今年稻谷最低收购价格", 0, 2),  # 同文本不同标签
        ("某高校发布招生简章", 3, 3),
    ]
    flat = _flat(rows)
    clusters = build_clusters(flat)
    assignment, meta = assign_clusters(clusters, flat, config_of(20261226, 0.05, 0.05, 100))
    assert meta["cluster_stats"]["label_conflict"] == 1
    assert meta["cluster_stats"]["valid"] == 1
    assert any(info["reason"] == "label_conflict" for info in meta["quarantine"].values())
    assert len(assignment) == 1


def test_oversized_cluster_is_quarantined():
    rows = [("重复标题A", 0, i + 1) for i in range(5)] + [("独立标题B", 1, 99)]
    flat = _flat(rows)
    clusters = build_clusters(flat)
    assignment, meta = assign_clusters(clusters, flat, config_of(20261226, 0.05, 0.05, 3))
    assert meta["cluster_stats"]["oversized_cluster"] == 1
    assert meta["cluster_stats"]["valid"] == 1
    assert len(assignment) == 1


def test_deterministic_assignment_and_config_fingerprint():
    rows = [(f"独立新闻标题编号{i}之科技教育文化", i % 10, i + 1) for i in range(120)]
    flat = _flat(rows)
    cfg = config_of(20261226, 0.05, 0.05, 100)
    c1 = build_clusters(flat)
    c2 = build_clusters(flat)
    a1, m1 = assign_clusters(c1, flat, cfg)
    a2, m2 = assign_clusters(c2, flat, cfg)
    assert a1 == a2
    assert m1["cluster_stats"] == m2["cluster_stats"]
    assert config_fingerprint(cfg) == config_fingerprint(config_of(20261226, 0.05, 0.05, 100))
    assert config_fingerprint(cfg) != config_fingerprint(config_of(20261227, 0.05, 0.05, 100))
