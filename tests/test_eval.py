import json
from pathlib import Path

from imagegen_agent.evaluate import run_eval

BRIEFS = Path(__file__).resolve().parents[1] / "evals" / "briefs.jsonl"


def test_offline_eval_runs_and_reports(agent, tmp_path):
    summary = run_eval(agent, str(BRIEFS), str(tmp_path / "out"), limit=4)
    assert summary["briefs"] == 4
    assert summary["pass_rate_first"] == 0.0 and summary["pass_rate_agent"] == 1.0
    assert summary["coverage_agent"] > summary["coverage_first"]
    # The offline judge always answers "image 2". Because the order is randomised, a judge with
    # pure position bias cannot hand the agent a perfect win rate.
    assert summary["refined_runs"] == 4 and 0.0 < summary["pairwise_win_rate"] < 1.0
    assert (tmp_path / "out" / "report.md").read_text().startswith("# Eval report")
    assert len((tmp_path / "out" / "records.jsonl").read_text().splitlines()) == 4


def test_briefs_file_is_valid():
    from imagegen_agent.guard import parse_brief

    rows = [json.loads(l) for l in BRIEFS.read_text().splitlines() if l.strip()]
    assert len(rows) == 20 and len({r["id"] for r in rows}) == 20
    for r in rows:
        parse_brief(r)
