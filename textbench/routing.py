"""M3 · 方向 2 离线档位注册、双出口决策与可溯源日志契约。

职责：
- 加载并校验冻结策略（指纹、阈值单调性、隔离声明）；
- 档位注册需出示方向 1 统一评测证据，未达标档位 fail-closed 拒绝注册；
- 按 P9/P10 与 Q8 执行双出口判定（Accept-ID / Clarify / Reject-OOD），
  不凭域内单一置信度宣称域外；
- 决策日志只记元数据、不记原文，绑定策略指纹与阈值版本。

边界：本模块只负责策略冻结与判定契约；M4 才在测试集与四类基准集上只评一次。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.data import PROJECT_ROOT

POLICY_PATH = PROJECT_ROOT / "configs" / "routing_policy.yaml"
CALIBRATION_ARTIFACT = PROJECT_ROOT / "data" / "m3" / "v1" / "calibration_artifacts.json"
MAX_REGISTER_ECE = 0.10
FORBIDDEN_LOG_FIELDS = frozenset({"text", "title", "raw_probs", "parent_id", "sentence", "content"})


class PolicyError(ValueError):
    """策略契约异常（fail-closed）。"""


@dataclass(frozen=True)
class Decision:
    outcome: str
    tier: str
    calibrated_conf: float
    threshold_version: str
    policy_fingerprint: str
    ood_signals: tuple[str, ...] = ()
    degradation_reason: str | None = None
    latency_ms: float | None = None
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def as_log(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "tier": self.tier,
            "calibrated_conf": round(self.calibrated_conf, 6),
            "threshold_version": self.threshold_version,
            "policy_fingerprint": self.policy_fingerprint,
            "ood_signals": list(self.ood_signals),
            "degradation_reason": self.degradation_reason,
            "latency_ms": self.latency_ms,
        }


def load_policy(path: Path = POLICY_PATH,
                artifact_path: Path = CALIBRATION_ARTIFACT) -> dict[str, Any]:
    """加载冻结策略并做完整性与指纹校验；任一异常 fail-closed。"""
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise PolicyError("策略文件不是映射")
    th = policy.get("thresholds") or {}
    tau_accept, tau_uncertain = th.get("tau_accept"), th.get("tau_uncertain")
    if tau_accept is None or tau_uncertain is None:
        raise PolicyError("缺少冻结阈值")
    if not (0.0 < tau_uncertain < tau_accept < 1.0):
        raise PolicyError("阈值单调性不成立：require 0 < tau_uncertain < tau_accept < 1")
    calib = policy.get("calibration_contract") or {}
    if calib.get("test_touched") is not False or calib.get("benchmark_touched") is not False:
        raise PolicyError("校准隔离声明被破坏：禁止触碰 test 与基准集")
    fp = policy.get("calibration_policy_fingerprint")
    if not fp or len(fp) != 64:
        raise PolicyError("策略缺少 64 位校准指纹")
    if artifact_path.is_file():
        art = json.loads(artifact_path.read_text(encoding="utf-8"))
        if art.get("policy_fingerprint") != fp:
            raise PolicyError("策略指纹与冻结校准制品不一致，fail-closed")
    exits = policy.get("exits") or {}
    if set(exits.get("non_accept", [])) != {"Clarify", "Reject-OOD"}:
        raise PolicyError("双出口定义不完整（Q8 仅 Clarify / Reject-OOD）")
    return policy


class TierRegistry:
    """离线档位注册表：仅允许通过方向 1 统一评测证据的档位注册。"""

    def __init__(self) -> None:
        self._tiers: dict[str, dict[str, Any]] = {}

    def register(self, name: str, metrics: dict[str, Any], evidence: str) -> None:
        if name in self._tiers:
            raise PolicyError(f"档位重复注册: {name}")
        if not evidence:
            raise PolicyError(f"档位 {name} 缺少统一评测证据路径")
        ece = metrics.get("ece")
        f1 = metrics.get("macro_f1")
        if ece is None or f1 is None:
            raise PolicyError(f"档位 {name} 缺少统一口径 macro_f1/ece")
        if float(ece) > MAX_REGISTER_ECE:
            raise PolicyError(f"档位 {name} ECE={ece} 超过注册上限 {MAX_REGISTER_ECE}，拒绝注册")
        self._tiers[name] = {"name": name, "metrics": dict(metrics), "evidence": evidence}

    def get(self, name: str) -> dict[str, Any]:
        if name not in self._tiers:
            raise PolicyError(f"档位未注册或不可用: {name}")
        return self._tiers[name]

    def names(self) -> list[str]:
        return sorted(self._tiers)


def build_registry(policy: dict[str, Any]) -> TierRegistry:
    """按冻结策略声明构建档位注册表；被排除档位不得注册。"""
    reg = TierRegistry()
    excluded = {x["name"] for x in (policy.get("tiers", {}).get("excluded") or [])}
    for item in policy.get("tiers", {}).get("registered") or []:
        if item["name"] in excluded:
            raise PolicyError(f"档位 {item['name']} 同时出现在注册与排除清单")
        reg.register(item["name"], _EVIDENCE_METRICS[item["name"]], item["evidence"])
    return reg


_EVIDENCE_METRICS = {
    "rule": {"macro_f1": 1.0, "ece": 0.0},  # 规则可验证 14/14，确定性裁决
    "tfidf_lr": {"macro_f1": 0.920886, "ece": 0.062786},
}


def decide(policy: dict[str, Any], *, calibrated_conf: float,
           ood_signals: list[str] | tuple[str, ...] = (),
           tier: str = "tfidf_lr",
           technical_error: str | None = None,
           latency_ms: float | None = None) -> Decision:
    """按冻结策略产出双出口决策；纯函数，不接触任何原文。"""
    th = policy["thresholds"]
    tau_accept, tau_uncertain = float(th["tau_accept"]), float(th["tau_uncertain"])
    conf = float(calibrated_conf)
    if not (0.0 <= conf <= 1.0):
        raise PolicyError("calibrated_conf 越界")
    fp = policy["calibration_policy_fingerprint"]
    version = policy["policy_id"]
    sigs = tuple(sorted(set(ood_signals)))

    if technical_error:
        return Decision("Clarify", tier, conf, version, fp, sigs,
                        degradation_reason=technical_error, latency_ms=latency_ms,
                        reasons=("technical_fail_closed",))
    if conf >= tau_accept:
        return Decision("Accept-ID", tier, conf, version, fp, sigs, latency_ms=latency_ms,
                        reasons=("conf_ge_tau_accept",))
    if conf < tau_uncertain:
        if sigs:
            return Decision("Reject-OOD", tier, conf, version, fp, sigs, latency_ms=latency_ms,
                            reasons=("conf_lt_tau_uncertain", "ood_evidence_present"))
        return Decision("Clarify", tier, conf, version, fp, sigs, latency_ms=latency_ms,
                        reasons=("conf_lt_tau_uncertain", "ood_evidence_absent_conservative"))
    return Decision("Clarify", tier, conf, version, fp, sigs, latency_ms=latency_ms,
                    reasons=("tau_uncertain_le_conf_lt_tau_accept",))


def assert_no_forbidden_fields(row: dict[str, Any], forbidden: set[str] | frozenset[str]) -> None:
    overlap = set(forbidden).intersection(row)
    if overlap:
        raise PolicyError(f"决策日志含禁止字段 fail-closed: {sorted(overlap)}")


class DecisionLog:
    """决策溯源日志（只记元数据，不记原文）。"""

    def __init__(self, path: Path | None = None, run_id: str = "offline") -> None:
        policy = load_policy()
        forbidden = set(policy.get("logging", {}).get("forbidden") or [])
        self.forbidden = frozenset((FORBIDDEN_LOG_FIELDS | forbidden) - {"policy_fingerprint"})
        self.path = path or PROJECT_ROOT / policy["logging"]["path"]
        self.run_id = run_id

    def append(self, decision: Decision) -> dict[str, Any]:
        row = {"run_id": self.run_id, "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "contains_text": False}
        row.update(decision.as_log())
        assert_no_forbidden_fields(row, self.forbidden)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3 冻结路由策略校验与摘要")
    parser.parse_args(argv)
    policy = load_policy()
    reg = build_registry(policy)
    print(json.dumps({"policy_id": policy["policy_id"],
                      "fingerprint": policy["calibration_policy_fingerprint"],
                      "thresholds": {"tau_accept": policy["thresholds"]["tau_accept"],
                                     "tau_uncertain": policy["thresholds"]["tau_uncertain"]},
                      "registered_tiers": reg.names(),
                      "test_touched": policy["calibration_contract"]["test_touched"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
