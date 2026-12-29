"""Command line: ingest, ask, serve, eval."""

import argparse
import json
import sys
from pathlib import Path

from .answer import Answerer, AnswerError, Citation, Text, has_credentials
from .config import Settings
from .embeddings import MiniLMEmbedder
from .evaluate import evaluate_answers, evaluate_retrieval, load_questions, retrieval_table
from .loaders import LOADERS, UnreadableDocument
from .pipeline import MODES, Pipeline
from .store import Store

NO_CREDENTIALS = "No Claude API credentials found. Set ANTHROPIC_API_KEY to get written answers."


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help)
        sub.add_argument("--collection", default="papers")
        return sub

    ingest = command("ingest", "index files or folders")
    ingest.add_argument("paths", nargs="+", type=Path)
    ingest.add_argument("--titles", type=Path, help="JSON file mapping file names to titles")

    ask = command("ask", "ask a question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, default="hybrid")

    serve = command("serve", "start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    evaluate = command("eval", "measure quality on the labelled questions")
    evaluate.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    evaluate.add_argument("--answers", action="store_true", help="also grade answers (paid API)")
    evaluate.add_argument("--output", type=Path, help="write the full report as JSON")
    return parser


def _ingest(args: argparse.Namespace, pipeline: Pipeline) -> int:
    titles = json.loads(args.titles.read_text("utf-8")) if args.titles else {}
    files = [
        file
        for path in args.paths
        for file in (sorted(path.rglob("*")) if path.is_dir() else [path])
        if not path.is_dir() or file.suffix.lower() in LOADERS
    ]
    failed = 0
    for file in files:
        try:
            count = pipeline.ingest(file, args.collection, titles.get(file.name))
            print(f"{file.name}: {f'{count} chunks' if count else 'unchanged'}")
        except (UnreadableDocument, OSError) as exc:
            failed += 1
            print(f"skipped: {exc}", file=sys.stderr)
    return 1 if failed or not files else 0


def _ask(args: argparse.Namespace, pipeline: Pipeline, answerer: Answerer, top_k: int) -> int:
    passages = pipeline.search(args.question, args.collection, top_k, args.mode)
    if not has_credentials():
        print(NO_CREDENTIALS + " Best matching passages:\n", file=sys.stderr)
        for i, p in enumerate(passages, 1):
            print(f"[{i}] {p.title}, page {p.page}\n{p.text}\n")
        return 0
    cited: list[Citation] = []
    try:
        for part in answerer.stream(args.question, passages):
            if isinstance(part, Text):
                print(part.text, end="", flush=True)
                continue
            if part not in cited:
                cited.append(part)
            print(f" [{cited.index(part) + 1}]", end="", flush=True)
    except AnswerError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    print("\n")
    for i, citation in enumerate(cited, 1):
        p = passages[citation.passage]
        print(f'[{i}] {p.title}, page {p.page}: "{citation.quote}"')
    return 0


def _eval(args: argparse.Namespace, pipeline: Pipeline, answerer: Answerer, top_k: int) -> int:
    questions = load_questions(args.questions)
    if not pipeline.store.documents(args.collection):
        print("The collection is empty. Ingest the papers first.", file=sys.stderr)
        return 1
    if args.answers and not has_credentials():
        print(NO_CREDENTIALS, file=sys.stderr)
        return 1
    report = {"retrieval": evaluate_retrieval(pipeline, questions, args.collection)}
    print(retrieval_table(report["retrieval"]))
    if args.answers:
        try:
            report["answers"] = evaluate_answers(
                pipeline, answerer, questions, args.collection, top_k
            )
        except AnswerError as exc:
            print(exc, file=sys.stderr)
            return 1
        for name, value in report["answers"].items():
            if name != "rows" and value is not None:
                print(f"{name}: {value:.0%}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return 0


def main() -> int:
    args = _parser().parse_args()
    settings = Settings()
    pipeline = Pipeline(Store(settings.db_path), MiniLMEmbedder(settings.model_dir))
    answerer = Answerer(settings.model, settings.effort)
    match args.command:
        case "ingest":
            return _ingest(args, pipeline)
        case "ask":
            return _ask(args, pipeline, answerer, settings.top_k)
        case "eval":
            return _eval(args, pipeline, answerer, settings.top_k)
        case _:
            import uvicorn

            from .api import create_app

            app = create_app(pipeline, answerer, settings)
            uvicorn.run(app, host=args.host, port=args.port)
            return 0


if __name__ == "__main__":
    sys.exit(main())
