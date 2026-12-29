"""D1 数据契约测试：行数、标签空间、坏行 fail-closed。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from textbench.data import (
    PROJECT_ROOT,
    DataContractError,
    load_all,
    load_split,
    load_labels,
    source_dir,
)


@pytest.mark.skipif(
    not os.environ.get("TEXTBENCH_DATA_DIR")
    and not (PROJECT_ROOT / "data" / "raw" / "train.txt").is_file(),
    reason="未配置外部只读源数据目录（TEXTBENCH_DATA_DIR）",
)
def test_labels_and_row_counts():
    root = source_dir()
    labels = load_labels(root)
    assert len(labels) == 10
    splits, labels, fps = load_all(root)
    assert len(labels) == 10
    assert len(splits["train"]) == 180000
    assert len(splits["dev"]) == 10000
    assert len(splits["test"]) == 10000
    assert set(fps) == {"train.txt", "dev.txt", "test.txt", "class.txt", "stopwords.txt"}


def test_bad_line_fail_closed(tmp_path: Path):
    (tmp_path / "class.txt").write_text("a\nb", encoding="utf-8")
    (tmp_path / "train.txt").write_text("正常标题\t0\n坏行无分隔符\n", encoding="utf-8")
    (tmp_path / "dev.txt").write_text("标题\t1\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("标题\t0\n", encoding="utf-8")
    (tmp_path / "stopwords.txt").write_text("的\n", encoding="utf-8")
    labels = load_labels(tmp_path)
    with pytest.raises(DataContractError, match="契约破坏"):
        load_split("train", tmp_path, labels)


def test_rsplit_protects_embedded_tab(tmp_path: Path):
    (tmp_path / "class.txt").write_text("a\nb", encoding="utf-8")
    (tmp_path / "train.txt").write_text("标题\t含制表符\t1\n", encoding="utf-8")
    (tmp_path / "dev.txt").write_text("标题\t0\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("标题\t0\n", encoding="utf-8")
    (tmp_path / "stopwords.txt").write_text("的\n", encoding="utf-8")
    labels = load_labels(tmp_path)
    rows = load_split("train", tmp_path, labels)
    assert rows[0].text == "标题\t含制表符"
    assert rows[0].label == 1
