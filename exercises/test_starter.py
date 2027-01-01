import pytest

from exercises.starter import (
    chunk_text,
    has_citation,
    rrf_fuse,
    safe_calc,
    tokenize,
)


def test_chunk_text_short() -> None:
    assert chunk_text("你好，A1。") == ["你好，A1。"]


def test_chunk_text_empty() -> None:
    assert chunk_text("") == []


def test_chunk_text_long() -> None:
    chunks = chunk_text("a" * 2000, chunk_size=500, overlap=100)
    assert len(chunks) >= 4
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_safe_calc_priority() -> None:
    assert safe_calc("2 + 3 * 4") == 14


def test_safe_calc_power() -> None:
    assert safe_calc("2 ** 3") == 8


def test_safe_calc_rejects_code() -> None:
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('dir')")


def test_rrf_fuse() -> None:
    scores = rrf_fuse([[1, 2], [2, 3]])
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[3] == pytest.approx(1 / 62)


def test_has_citation() -> None:
    assert has_citation("答案 [1]", 2)
    assert not has_citation("答案 [3]", 2)
    assert not has_citation("没有引用", 2)


def test_tokenize() -> None:
    assert tokenize("A1 项目") == ["a1", "项", "目"]
