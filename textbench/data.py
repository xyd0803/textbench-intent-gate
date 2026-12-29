"""只读数据接入与解析契约（D1 源数据接入与只读适配域）。

职责：项目根锚定、只读加载、格式/标签 fail-closed 校验、源指纹计算。
边界：不做切分、不去重、不修改标签或文本；源目录仅只读引用，不复制进仓库。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS = ("train", "dev", "test")
DATA_FILES = ("train.txt", "dev.txt", "test.txt", "class.txt", "stopwords.txt")


class DataContractError(Exception):
    """源数据契约破坏时抛出，调用方必须 fail-closed 中止。"""


@dataclass(frozen=True)
class Record:
    text: str
    label: int
    line_no: int


@dataclass(frozen=True)
class FileFingerprint:
    name: str
    sha256: str
    size_bytes: int
    rows: int


def source_dir() -> Path:
    """配置化只读源目录，相对路径锚定项目根，禁止依赖 cwd。"""
    override = os.environ.get("TEXTBENCH_DATA_DIR")
    path = Path(override) if override else DEFAULT_SOURCE_DIR
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_dir():
        raise DataContractError(
            f"源目录不存在或不可读: {path}；请设置 TEXTBENCH_DATA_DIR 指向只读源数据目录"
            "（需含 train.txt / dev.txt / test.txt / class.txt / stopwords.txt）"
        )
    return path.resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_sources(root: Path) -> dict[str, FileFingerprint]:
    """计算全部源文件的 SHA256 与行数，作为不可变运行溯源依据。"""
    out: dict[str, FileFingerprint] = {}
    for name in DATA_FILES:
        p = root / name
        if not p.is_file():
            raise DataContractError(f"缺少源文件: {p}")
        with p.open("r", encoding="utf-8") as f:
            rows = sum(1 for _ in f)
        out[name] = FileFingerprint(
            name=name,
            sha256=sha256_file(p),
            size_bytes=p.stat().st_size,
            rows=rows,
        )
    return out


def load_labels(root: Path) -> list[str]:
    p = root / "class.txt"
    labels = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels or len(labels) != len(set(labels)):
        raise DataContractError(f"类别表为空或存在重复: {p}")
    return labels


def load_split(split: str, root: Path, labels: list[str]) -> list[Record]:
    """读取单个 split；坏行、空文本、标签越界一律 fail-closed。"""
    if split not in SPLITS:
        raise DataContractError(f"非法 split: {split}")
    p = root / f"{split}.txt"
    records: list[Record] = []
    errors: list[str] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if "\t" not in line:
                errors.append(f"line {line_no}: 缺少制表符分隔符")
                continue
            text, label_str = line.rsplit("\t", 1)
            if not text.strip():
                errors.append(f"line {line_no}: 文本为空")
                continue
            if not label_str.isdigit():
                errors.append(f"line {line_no}: 标签非整数 {label_str!r}")
                continue
            label = int(label_str)
            if not (0 <= label < len(labels)):
                errors.append(f"line {line_no}: 标签越界 {label}")
                continue
            records.append(Record(text=text, label=label, line_no=line_no))
    if errors:
        sample = "; ".join(errors[:10])
        raise DataContractError(
            f"源数据契约破坏，已中止: {p} sha256={sha256_file(p)} "
            f"坏行 {len(errors)} 条，首 10 条: {sample}"
        )
    return records


def load_all(root: Path | None = None) -> tuple[dict[str, list[Record]], list[str], dict[str, FileFingerprint]]:
    """统一入口：返回 (splits, labels, fingerprints)。"""
    src = root if root is not None else source_dir()
    labels = load_labels(src)
    fps = fingerprint_sources(src)
    splits = {name: load_split(name, src, labels) for name in SPLITS}
    return splits, labels, fps


def run_context() -> dict[str, str]:
    """不可变运行溯源五元组中的环境/代码版本信息。"""
    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project_root": str(PROJECT_ROOT),
        "source_dir": str(source_dir()),
        "code_version": "stage1-audit-r1",
    }
