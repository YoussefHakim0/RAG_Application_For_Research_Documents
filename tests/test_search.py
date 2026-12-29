import pytest

from paper_rag.evaluate import Question, evaluate_retrieval, first_relevant_rank
from paper_rag.pipeline import MODES, reciprocal_rank_fusion


def test_fusion_prefers_items_found_by_both():
    assert reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])[0] == 2


@pytest.mark.parametrize("mode", MODES)
def test_search_finds_the_right_document(pipeline, cv, tmp_path, mode):
    other = tmp_path / "recipe.txt"
    other.write_text("Boil the pasta for nine minutes.")
    pipeline.ingest(cv, "me")
    pipeline.ingest(other, "me")
    assert pipeline.search("search engine in Python", "me", 1, mode)[0].document == "cv.md"


def test_collections_are_separate(pipeline, cv):
    pipeline.ingest(cv, "me")
    assert pipeline.search("Python", "papers") == []


def test_ingest_skips_unchanged_files_and_replaces_changed_ones(pipeline, cv):
    assert pipeline.ingest(cv, "me") == 1
    assert pipeline.ingest(cv, "me") == 0
    pipeline.search("Python", "me")  # fills the vector cache
    cv.write_text("Sam now writes Rust.")
    assert pipeline.ingest(cv, "me") == 1
    for mode in MODES:
        texts = [p.text for p in pipeline.search("Sam writes", "me", mode=mode)]
        assert texts == ["Sam now writes Rust."]


def test_deleted_documents_disappear(pipeline, cv):
    pipeline.ingest(cv, "me")
    assert pipeline.store.delete("me", "cv.md")
    assert all(pipeline.search("Python", "me", mode=mode) == [] for mode in MODES)


@pytest.mark.parametrize("query", ['"', "AND OR NOT", "title:*", "the of", "?!", "C++ (Python"])
def test_any_query_text_is_safe(pipeline, cv, query):
    pipeline.ingest(cv, "me")
    pipeline.search(query, "me")


def test_retrieval_report(pipeline, cv):
    pipeline.ingest(cv, "me")
    good = Question("q1", "What does Sam speak?", "cv.md", ["arabic AND English"], [["Arabic"]])
    bad = Question("q2", "What does Sam cook?", "cv.md", ["pasta"], [["pasta"]])
    unanswerable = Question("u1", "Who?", None, [], [])
    assert first_relevant_rank(good, pipeline.search(good.question, "me")) == 1
    report = evaluate_retrieval(pipeline, [good, bad, unanswerable], "me")["hybrid"]
    assert report["recall@1"] == report["mrr@10"] == 0.5
    assert report["missed@10"] == ["q2"]
