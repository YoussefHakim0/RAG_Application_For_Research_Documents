"""HTTP API and web page. Built for local use: there is no login."""

import json
import tempfile
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path, PurePath

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .answer import Answerer, AnswerError, Citation, Text, has_credentials
from .config import Settings
from .loaders import UnreadableDocument
from .pipeline import Mode, Pipeline

MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    collection: str = Field("papers", min_length=1, max_length=64)
    mode: Mode = "hybrid"


def _event(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


def create_app(
    pipeline: Pipeline, answerer: Answerer, settings: Settings, can_answer: bool | None = None
) -> FastAPI:
    app = FastAPI(title="paper-rag")
    can_answer = has_credentials() if can_answer is None else can_answer

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/status")
    def status(collection: str = "papers") -> dict:
        documents = pipeline.store.documents(collection)
        return {
            "can_answer": can_answer,
            "model": settings.model,
            "documents": [asdict(d) for d in documents],
        }

    @app.post("/api/documents", status_code=201)
    def upload(file: UploadFile, collection: str = "papers") -> dict:
        # Browsers may send a path; keep only the last part.
        name = PurePath((file.filename or "").replace("\\", "/")).name
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 30 MB.")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{PurePath(name).suffix}"
            path.write_bytes(content)
            try:
                chunks = pipeline.ingest(path, collection, name=name)
            except UnreadableDocument as exc:
                raise HTTPException(422, str(exc).replace(path.name, name)) from exc
        return {"name": name, "chunks": chunks}

    @app.delete("/api/documents/{name}", status_code=204)
    def delete(name: str, collection: str = "papers") -> None:
        if not pipeline.store.delete(collection, name):
            raise HTTPException(404, "No such document.")

    @app.post("/api/ask")
    def ask(request: AskRequest) -> StreamingResponse:
        """Server-sent events: `passages`, then `text` and `citation`, then `done` or `error`."""
        passages = pipeline.search(
            request.question, request.collection, settings.top_k, request.mode
        )

        def events() -> Iterator[str]:
            yield _event("passages", {"passages": [asdict(p) for p in passages]})
            if can_answer:
                try:
                    for part in answerer.stream(request.question, passages):
                        match part:
                            case Text(text):
                                yield _event("text", {"text": text})
                            case Citation(passage, quote):
                                yield _event("citation", {"passage": passage, "quote": quote})
                except AnswerError as exc:
                    yield _event("error", {"message": str(exc)})
                    return
            yield _event("done", {})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
