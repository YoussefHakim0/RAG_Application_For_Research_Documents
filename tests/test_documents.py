import pytest

from paper_rag.chunking import chunk_pages, split_sentences
from paper_rag.loaders import Page, UnreadableDocument, clean, load


def count(text):
    return len(text.split())


def sentences(n, words=10):
    return " ".join("S" + f"{i} " + "word " * (words - 2) + "end." for i in range(n))


def test_clean_repairs_pdf_text():
    assert clean("e\ufb03cient retrie-\r\nval\x01") == "efficient retrieval"
    assert clean("dual\ufffe\r\nencoder") == "dualencoder"


def test_sentences_do_not_split_after_abbreviations():
    text = "Lewis et al. (2020) use e.g. BM25. It works."
    assert split_sentences(text) == ["Lewis et al. (2020) use e.g. BM25.", "It works."]


def test_chunks_stay_within_the_limit_and_overlap():
    chunks = chunk_pages([Page(1, sentences(20))], count, max_tokens=50, overlap_tokens=10)
    assert all(count(c.text) <= 50 + 10 for c in chunks)
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert split_sentences(after.text)[0] == split_sentences(before.text)[-1]


def test_no_sentence_is_lost():
    chunks = chunk_pages([Page(1, sentences(23))], count, max_tokens=50, overlap_tokens=10)
    found = {s for c in chunks for s in split_sentences(c.text)}
    assert found == set(split_sentences(sentences(23)))


def test_chunks_never_cross_pages():
    pages = [Page(1, "First page."), Page(2, "Second page.")]
    chunks = chunk_pages(pages, count)
    assert [(c.page, c.text) for c in chunks] == [(1, "First page."), (2, "Second page.")]


def test_text_without_sentences_is_still_split():
    chunks = chunk_pages([Page(1, "cell " * 500)], count, max_tokens=50, overlap_tokens=10)
    assert all(count(c.text) <= 60 for c in chunks)
    assert sum(count(c.text) for c in chunks) >= 500


@pytest.mark.parametrize(
    ("name", "content"), [("a.docx", b"x"), ("empty.txt", b"  \n"), ("broken.pdf", b"not a pdf")]
)
def test_unreadable_files_are_reported(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(UnreadableDocument, match=name):
        load(path)
