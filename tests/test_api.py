import json

import pytest
from fastapi.testclient import TestClient

from paper_rag import api
from paper_rag.answer import AnswerError, Citation, Text
from paper_rag.config import Settings


class FakeAnswerer:
    def __init__(self, error=None):
        self.error = error

    def stream(self, question, passages):
        yield Text("Sam speaks Arabic")
        yield Citation(0, passages[0].text)
        if self.error:
            raise AnswerError(self.error)


def make_client(pipeline, can_answer=True, error=None):
    return TestClient(api.create_app(pipeline, FakeAnswerer(error), Settings(), can_answer))


def ask(client, **extra):
    body = {"question": "What does Sam speak?", "collection": "me", **extra}
    response = client.post("/api/ask", json=body)
    assert response.status_code == 200
    lines = [part.split("\n") for part in response.text.strip().split("\n\n")]
    return [(kind.removeprefix("event: "), json.loads(data[6:])) for kind, data in lines]


def upload(client, name, content):
    return client.post("/api/documents?collection=me", files={"file": (name, content)})


def test_upload_ask_delete(pipeline):
    client = make_client(pipeline)
    response = upload(client, "../../my cv.txt", b"Sam speaks Arabic.")
    assert response.status_code == 201
    assert response.json() == {"name": "my cv.txt", "chunks": 1}

    events = ask(client)
    assert [kind for kind, _ in events] == ["passages", "text", "citation", "done"]
    assert events[0][1]["passages"][0]["title"] == "my cv"

    assert client.delete("/api/documents/my cv.txt?collection=me").status_code == 204
    assert client.get("/api/status?collection=me").json()["documents"] == []


def test_without_credentials_only_passages_are_returned(pipeline, cv):
    pipeline.ingest(cv, "me")
    assert [kind for kind, _ in ask(make_client(pipeline, can_answer=False))] == [
        "passages",
        "done",
    ]


def test_answer_errors_reach_the_page(pipeline, cv):
    pipeline.ingest(cv, "me")
    assert ask(make_client(pipeline, error="Rate limited"))[-1] == (
        "error",
        {"message": "Rate limited"},
    )


@pytest.mark.parametrize("name", ["photo.png", "broken.pdf", ""])
def test_bad_uploads_are_rejected(pipeline, name):
    assert upload(make_client(pipeline), name, b"x").status_code == 422


def test_large_uploads_are_rejected(pipeline, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert upload(make_client(pipeline), "a.txt", b"x" * 11).status_code == 413
