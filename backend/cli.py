"""CLI entrypoint for Talent Market Scout with SQLite checkpointing and interactive interrupts."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from backend.scout.config import CHECKPOINT_DB_PATH, open_store
from backend.scout.graph import build_graph
from backend.scout.output.render import render_markdown
from backend.scout.schemas import HiringRequest
from backend.scout.tools.adzuna import AdzunaAuthError


def run_cli(
    query: str,
    require_plan_review: bool = False,
    preset_answers: list[str] | None = None,
    thread_id: str | None = None,
) -> int:
    tid = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": tid}, "recursion_limit": 100}

    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH)) as checkpointer, open_store() as store:
        if hasattr(store, "setup"):
            store.setup()
        graph = build_graph(checkpointer=checkpointer, store=store)

        initial_state = {
            "request": HiringRequest(raw_query=query),
            "require_plan_review": require_plan_review,
        }

        try:
            result = graph.invoke(initial_state, config=config)
            while "__interrupt__" in result and result["__interrupt__"]:
                interrupts = result["__interrupt__"]
                payload = interrupts[0].value

                if isinstance(payload, list):
                    print("\nClarification needed:")
                    for idx, q in enumerate(payload, start=1):
                        print(f"  {idx}. {q}")
                    if preset_answers is not None:
                        answers = preset_answers
                        preset_answers = None
                        print(f"Using preset answers: {answers}")
                    else:
                        answers = []
                        for idx in range(len(payload)):
                            ans = input(f"Answer {idx + 1}: ").strip()
                            answers.append(ans)
                    result = graph.invoke(Command(resume=answers), config=config)

                elif isinstance(payload, dict) and "plan" in payload:
                    print("\nProposed Search Plan:")
                    if payload.get("error"):
                        print(payload["error"])
                    print(json.dumps(payload["plan"], indent=2))
                    while True:
                        raw = input("Press Enter to approve, or enter JSON overrides: ").strip()
                        if not raw:
                            resume_val = True
                            break
                        try:
                            resume_val = json.loads(raw)
                            break
                        except json.JSONDecodeError as exc:
                            print(f"Invalid JSON ({exc}). Try again or press Enter to approve.")
                    result = graph.invoke(Command(resume=resume_val), config=config)
                else:
                    raw = input(f"\nInterrupt ({payload}): ").strip()
                    result = graph.invoke(Command(resume=raw), config=config)

        except AdzunaAuthError as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            return 1

        brief = result.get("brief")
        paths = result.get("output_paths") or {}
        if brief is not None:
            print("\n" + render_markdown(brief))
        if paths:
            print(f"Saved JSON: {paths.get('json')}")
            print(f"Saved Markdown: {paths.get('markdown')}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout CLI")
    parser.add_argument("query", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument(
        "--review-plan",
        action="store_true",
        help="Pause for search plan approval before fetching postings.",
    )
    parser.add_argument(
        "--answers",
        nargs="*",
        default=None,
        help="Optional preset clarification answers for non-interactive runs.",
    )
    parser.add_argument("--thread-id", default=None, help="Optional LangGraph thread_id.")
    args = parser.parse_args()
    raise SystemExit(
        run_cli(
            query=args.query,
            require_plan_review=args.review_plan,
            preset_answers=args.answers,
            thread_id=args.thread_id,
        )
    )


if __name__ == "__main__":
    main()
