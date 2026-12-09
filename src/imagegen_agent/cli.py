"""Command line: `imagegen run "a brief"`, `imagegen eval`, `imagegen styles add`."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .agent import build_agent
from .config import Settings
from .guard import parse_brief
from .schemas import BriefRejected, ImageBlocked


def _settings(args: argparse.Namespace) -> Settings:
    s = Settings()
    if args.offline:
        s = replace(s, llm_backend="fake", image_provider="fake", bucket="")
    if getattr(args, "provider", None):
        s = replace(s, image_provider=args.provider)
    if getattr(args, "rounds", None):
        s = replace(s, max_rounds=args.rounds)
    return s


def cmd_run(args: argparse.Namespace) -> int:
    agent = build_agent(_settings(args))
    body = {"brief": args.brief, "style": args.style, "aspect_ratio": args.aspect_ratio,
            "must_include": args.include or [], "avoid": args.avoid or []}
    if args.seed is not None:
        body["seed"] = args.seed
    try:
        brief = parse_brief(body)
        result = agent.run(brief, progress=lambda ev, d: print(f"[{ev}] {json.dumps(d)}", file=sys.stderr))
    except (BriefRejected, ImageBlocked, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    best = result.best
    print(json.dumps({
        "job_id": result.job_id,
        "passed": result.passed,
        "stop_reason": result.stop_reason,
        "best_image": agent.store.url(best.image_key, agent.settings.presign_seconds),
        "best_score": best.critique.overall if best.critique else None,
        "rounds": len(result.rounds),
        "seconds": result.total_seconds,
    }, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import run_eval

    summary = run_eval(build_agent(_settings(args)), args.briefs, args.out, limit=args.limit)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_style_add(args: argparse.Namespace) -> int:
    agent = build_agent(_settings(args))
    path = Path(args.file)
    ext = path.suffix.lower().lstrip(".")
    if ext not in ("jpg", "jpeg", "png", "webp"):
        print("error: use a JPG, PNG or WebP picture", file=sys.stderr)
        return 2
    key = f"{agent.settings.style_prefix}{args.name}.{ext}"
    agent.store.put(key, path.read_bytes(), f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}")
    print(f"saved {key}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="imagegen", description="Plan, generate, critique and refine images on Bedrock")
    p.add_argument("--offline", action="store_true", help="fake Claude and a fake image model; no AWS calls")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate an image for one brief")
    r.add_argument("brief")
    r.add_argument("--style", default="default")
    r.add_argument("--aspect-ratio", default="1:1")
    r.add_argument("--include", action="append", help="must appear in the image (repeatable)")
    r.add_argument("--avoid", action="append", help="must not appear (repeatable)")
    r.add_argument("--seed", type=int)
    r.add_argument("--provider", choices=["style-guide", "sd35", "nova-canvas", "fake"])
    r.add_argument("--rounds", type=int)
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="run the eval set and write a report")
    e.add_argument("--briefs", default="evals/briefs.jsonl")
    e.add_argument("--out", default="evals/results/latest")
    e.add_argument("--limit", type=int)
    e.add_argument("--provider", choices=["style-guide", "sd35", "nova-canvas", "fake"])
    e.add_argument("--rounds", type=int)
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("style-add", help="upload a reference picture as a named style")
    s.add_argument("name")
    s.add_argument("file")
    s.set_defaults(func=cmd_style_add)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
