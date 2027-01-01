from app.services.chunking import chunk_text


def test_short_text_returns_one_chunk() -> None:
    assert chunk_text("你好，A1。", chunk_size=800, overlap=100) == ["你好，A1。"]


def test_empty_text_returns_empty_list() -> None:
    assert chunk_text("") == []


def test_long_text_is_chunked_with_overlap_and_size_limit() -> None:
    chunks = chunk_text("a" * 2000, chunk_size=500, overlap=100)
    assert len(chunks) >= 4
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert chunks[0].startswith("a")
