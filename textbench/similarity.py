"""共享相似度判定（审计与切分的单一事实来源）。

职责：规范化文本、64 位 SimHash、汉明距离、块索引近重复候选对。
边界：参数一经锁定不得在单一模块内单独调整；变更须同步影响审计与切分口径并重走门禁。
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Sequence

BITS = 64
BLOCKS = 4
BLOCK_BITS = BITS // BLOCKS
BLOCK_MASK = (1 << BLOCK_BITS) - 1
HAMMING_THRESHOLD = 3
SHINGLE_N = 2

CONFIG = {
    "bits": BITS,
    "shingle_n": SHINGLE_N,
    "blocks": BLOCKS,
    "block_bits": BLOCK_BITS,
    "hamming_threshold": HAMMING_THRESHOLD,
}


def norm_text(text: str) -> str:
    """去全部空白并 strip，用于精确等价键。"""
    return re.sub(r"\s+", "", text).strip()


def simhash(text: str) -> int:
    """字符 2-gram 加权的 64 位 SimHash，用于近似重复候选检测。"""
    clean = re.sub(r"\s+", "", text)
    if len(clean) < SHINGLE_N:
        shingles = [clean] if clean else []
    else:
        shingles = [clean[i : i + SHINGLE_N] for i in range(len(clean) - SHINGLE_N + 1)]
    vec = [0] * BITS
    for s in shingles:
        h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
        for b in range(BITS):
            vec[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(BITS):
        if vec[b] > 0:
            out |= 1 << b
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def block_keys(h: int) -> list[tuple[int, int]]:
    return [(blk, (h >> (blk * BLOCK_BITS)) & BLOCK_MASK) for blk in range(BLOCKS)]


def near_pairs(texts: Sequence[str], ranks: Sequence[int] | None = None) -> list[tuple[int, int, int]]:
    """返回 (i, j, hamming) 近似候选对，i < j 且汉明距离 <= 阈值。

    ranks 若提供，仅输出 ranks[i] != ranks[j] 的跨组对（审计器按 split 分组使用）；
    切分器不传 ranks，需覆盖同集与跨集全部等价关系以构建连通分量。
    """
    hashes = [simhash(t) for t in texts]
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        for key in block_keys(h):
            index[key].append(i)
    pairs: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for i, h in enumerate(hashes):
        candidates: set[int] = set()
        for key in block_keys(h):
            for j in index.get(key, ()):
                if j >= i:
                    continue
                if ranks is not None and ranks[j] == ranks[i]:
                    continue
                candidates.add(j)
        for j in candidates:
            pair = (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            d = hamming(hashes[j], h)
            if d <= HAMMING_THRESHOLD:
                pairs.append((j, i, d))
    return pairs
