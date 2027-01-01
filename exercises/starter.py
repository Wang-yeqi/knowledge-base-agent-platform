from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """把文本切成不超过 chunk_size 的片段，相邻片段有 overlap 重叠。

    要求：
    - 空文本返回 [];
    - 短文本返回 [text]（去掉首尾空白后）;
    - 长文本尽量在中文句号/换行处截断;
    - 每个片段长度 <= chunk_size。
    """
    raise NotImplementedError


def safe_calc(expression: str) -> float:
    """只允许数字、四则运算、括号、乘方、正负号；禁止函数调用/属性访问/变量。"""
    raise NotImplementedError


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion.

    rankings 是多个有序列表（例如向量检索结果、BM25 检索结果）。
    每个列表中的 rank 从 1 开始，得分 += 1 / (k + rank)。
    """
    raise NotImplementedError


def has_citation(answer: str, max_index: int) -> bool:
    """答案里是否包含 [1] 到 [max_index] 的引用编号。"""
    raise NotImplementedError


def tokenize(text: str) -> list[str]:
    """简单英文/数字分词 + 中文按单字切分（练习用，不依赖 jieba）。"""
    raise NotImplementedError
