"""These run the real SDK against canned HTTP responses, so requests and parsing are tested."""

import json

import anthropic
import httpx2
import pytest

from paper_rag.answer import NOT_FOUND, Answerer, AnswerError, Citation, Text
from paper_rag.evaluate import Question, evaluate_answers, grade
from paper_rag.store import Passage

PASSAGE = Passage(7, "cv.md", "CV", 2, "Sam built a search engine. Sam speaks Arabic.")


def sse(blocks, stop_reason="end_turn"):
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    events = [{"type": "message_start", "message": message}]
    for i, deltas in enumerate(blocks):
        start = {"type": "text", "text": ""}
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    end = {"stop_reason": stop_reason, "stop_sequence": None}
    events.append({"type": "message_delta", "delta": end, "usage": {"output_tokens": 5}})
    events.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def text(value):
    return {"type": "text_delta", "text": value}


def cite(quote, index=0):
    return {
        "type": "citations_delta",
        "citation": {
            "type": "search_result_location",
            "cited_text": quote,
            "source": "cv.md#page=2",
            "title": "CV, page 2",
            "search_result_index": index,
            "start_block_index": 1,
            "end_block_index": 2,
        },
    }


def answerer(body="", status=200, requests=None):
    def handle(request):
        if requests is not None:
            requests.append(json.loads(request.content))
        kind = "text/event-stream" if status == 200 else "application/json"
        return httpx2.Response(status, text=body or "{}", headers={"content-type": kind})

    client = anthropic.Anthropic(
        api_key="test",
        base_url="https://api.test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    return Answerer("claude-opus-5-6", "medium", client)


def test_citations_follow_the_text_they_support():
    quote = "Sam speaks Arabic."
    body = sse([[cite(quote), text("Sam speaks "), cite(quote), text("Arabic")], [text(".")]])
    parts = list(answerer(body).stream("Languages?", [PASSAGE]))
    assert parts == [Text("Sam speaks "), Text("Arabic"), Citation(0, quote), Text(".")]


def test_request_sends_one_block_per_sentence_with_citations_on():
    requests = []
    answerer(sse([[text("ok")]]), requests=requests).answer("Languages?", [PASSAGE])
    result, question = requests[0]["messages"][0]["content"]
    assert [b["text"] for b in result["content"]] == [
        "Sam built a search engine.",
        "Sam speaks Arabic.",
    ]
    assert result["citations"] == {"enabled": True}
    assert result["title"] == "CV, page 2"
    assert question == {"type": "text", "text": "Languages?"}


def test_no_passages_means_no_api_call():
    requests = []
    answer = answerer(requests=requests).answer("Anything?", [])
    assert not answer.found
    assert requests == []


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_incomplete_answers_raise(reason):
    with pytest.raises(AnswerError):
        answerer(sse([[text("Sam")]], reason)).answer("?", [PASSAGE])


@pytest.mark.parametrize("status", [401, 429, 500])
def test_api_errors_become_answer_errors(status):
    with pytest.raises(AnswerError):
        answerer(status=status).answer("?", [PASSAGE])


def test_grading(pipeline, cv):
    question = Question("q", "Languages?", "cv.md", ["speaks Arabic"], [["arabic"], ["x", "sam"]])
    right = answerer(sse([[text("Sam speaks Arabic"), cite("Sam speaks Arabic.")]]))
    result = grade(question, right.answer("?", [PASSAGE]), [PASSAGE])
    assert result == {"abstained": False, "correct": True, "cited_right_document": True}

    pipeline.ingest(cv, "me")
    silent = answerer(sse([[text(NOT_FOUND + " Only a CV.")]]))
    unanswerable = Question("u", "Sam's age?", None, [], [])
    report = evaluate_answers(pipeline, silent, [question, unanswerable], "me", 3)
    assert report["wrongly_abstained"] == 1
    assert report["correctly_abstained"] == 1
    assert report["correct"] == 0
