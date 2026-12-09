"""Does the critique-and-refine loop make images better than a single shot?

For every brief in the eval set the agent runs normally. Round 0 is exactly what a
one-shot pipeline (like a plain prompt -> image Lambda) would have returned, so each
run gives a paired comparison: first image vs the agent's final pick.

Metrics
- checklist coverage: share of checklist items the critic can see (round 0 vs best)
- pass rate: overall >= PASS_SCORE and nothing missing (round 0 vs best)
- blind pairwise win rate: a separate judge call sees both images in random order and
  picks the one that fits the brief better. This guards against the critic grading its
  own revisions generously.
- rounds used, latency, Claude tokens, image calls (cost drivers)
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

from .agent import ImageAgent
from .guard import parse_brief
from .llm import LLMUnavailable

PAIRWISE_SYSTEM = """You compare two images made for the same brief. Pick the one a demanding client would \
accept: correct subject, every requested item visible, nothing from the avoid list, no visual defects. \
Ignore which one was shown first. If they are equally good, pick the one with fewer defects."""

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": "string", "enum": ["1", "2"]}, "reason": {"type": "string"}},
    "required": ["winner", "reason"],
    "additionalProperties": False,
}


def load_briefs(path: str) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _coverage(critique: dict[str, Any] | None, checklist: list[str]) -> float | None:
    if not critique or not checklist:
        return None
    return 1 - len(critique["missing"]) / len(checklist)


def pairwise(agent: ImageAgent, brief_text: str, first: bytes, best: bytes, rng: random.Random) -> str:
    """Returns 'best', 'first' or 'error'. Order is randomised to cancel position bias."""
    swap = rng.random() < 0.5
    images = [best, first] if swap else [first, best]
    text = "<input>" + json.dumps({"brief": brief_text}) + "</input>"
    try:
        reply = agent.llm.call(system=PAIRWISE_SYSTEM, text=text, schema=PAIRWISE_SCHEMA, effort="high", images=images)
    except LLMUnavailable:
        return "error"
    picked_second = reply.data["winner"] == "2"
    return "best" if picked_second != swap else "first"


def run_eval(agent: ImageAgent, briefs_path: str, out_dir: str, limit: int | None = None, seed: int = 7) -> dict:
    rng = random.Random(seed)
    rows = load_briefs(briefs_path)[:limit]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        brief = parse_brief(row)
        result = agent.run(brief, job_id=f"eval-{row['id']}")
        d = result.to_dict()
        first, best = d["rounds"][0], d["rounds"][d["best_round"]]
        rec = {
            "id": row["id"],
            "category": row.get("category", ""),
            "rounds": len(d["rounds"]),
            "stop_reason": d["stop_reason"],
            "first_overall": first["critique"]["overall"] if first["critique"] else None,
            "best_overall": best["critique"]["overall"] if best["critique"] else None,
            "first_coverage": _coverage(first["critique"], first["plan"]["checklist"]),
            "best_coverage": _coverage(best["critique"], best["plan"]["checklist"]),
            "first_pass": bool(
                first["critique"]
                and first["critique"]["overall"] >= agent.settings.pass_score
                and not first["critique"]["missing"]
            ),
            "best_pass": d["passed"],
            "pairwise": "same"
            if d["best_round"] == 0
            else pairwise(agent, brief.text, agent.store.get(first["image_key"]), agent.store.get(best["image_key"]), rng),
            "seconds": d["total_seconds"],
            "usage": d["usage"],
        }
        records.append(rec)
        print(json.dumps(rec))
    summary = summarize(records)
    (out / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(report_md(summary, records))
    return summary


def _mean(xs: list[float | None]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    refined = [r for r in records if r["pairwise"] in ("best", "first")]
    secs = [r["seconds"] for r in records]
    return {
        "briefs": n,
        "pass_rate_first": round(sum(r["first_pass"] for r in records) / n, 3) if n else None,
        "pass_rate_agent": round(sum(r["best_pass"] for r in records) / n, 3) if n else None,
        "coverage_first": _mean([r["first_coverage"] for r in records]),
        "coverage_agent": _mean([r["best_coverage"] for r in records]),
        "overall_first": _mean([r["first_overall"] for r in records]),
        "overall_agent": _mean([r["best_overall"] for r in records]),
        "refined_runs": len(refined),
        "pairwise_win_rate": round(sum(r["pairwise"] == "best" for r in refined) / len(refined), 3) if refined else None,
        "mean_rounds": _mean([r["rounds"] for r in records]),
        "latency_p50_s": _pct(secs, 0.5),
        "latency_p95_s": _pct(secs, 0.95),
        "image_calls_per_brief": _mean([r["usage"]["image_calls"] for r in records]),
        "claude_input_tokens_per_brief": _mean([r["usage"]["input_tokens"] for r in records]),
        "claude_output_tokens_per_brief": _mean([r["usage"]["output_tokens"] for r in records]),
        "stop_reasons": {k: sum(r["stop_reason"] == k for r in records) for k in {r["stop_reason"] for r in records}},
    }


def report_md(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    s = summary
    lines = [
        "# Eval report",
        "",
        f"Briefs: {s['briefs']}",
        "",
        "| Metric | One shot (round 0) | Agent (best round) |",
        "|---|---|---|",
        f"| Pass rate | {s['pass_rate_first']} | {s['pass_rate_agent']} |",
        f"| Checklist coverage | {s['coverage_first']} | {s['coverage_agent']} |",
        f"| Critic overall score (0-10) | {s['overall_first']} | {s['overall_agent']} |",
        "",
        (f"Blind pairwise judge preferred the agent's image in {s['pairwise_win_rate']} of the "
        f"{s['refined_runs']} runs where the agent changed the image."),
        "",
        (f"Mean rounds {s['mean_rounds']} · latency p50 {s['latency_p50_s']} s, p95 {s['latency_p95_s']} s · "
        f"{s['image_calls_per_brief']} image calls and {s['claude_input_tokens_per_brief']} / "
        f"{s['claude_output_tokens_per_brief']} Claude input / output tokens per brief."),
        "",
        "| id | category | rounds | stop | first → best score | first → best coverage | pairwise |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['id']} | {r['category']} | {r['rounds']} | {r['stop_reason']} | "
            f"{r['first_overall']} → {r['best_overall']} | {r['first_coverage']} → {r['best_coverage']} | {r['pairwise']} |"
        )
    return "\n".join(lines) + "\n"


