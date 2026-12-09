"""AWS Lambda entry points.

The agent loop can take 30-60 s (up to three image + critique rounds), longer than API
Gateway's 30 s limit. So the API is asynchronous:

    POST /jobs        -> validates the brief, stores a job record, starts the worker, returns 202 + job_id
    GET  /jobs/{id}   -> job status; when done, presigned links to every round and the best image

`worker_handler` runs the agent and writes jobs/{id}/result.json.
"""
from __future__ import annotations

import base64
import json
import os
import time
import uuid
from dataclasses import asdict
from typing import Any

from .agent import build_agent
from .config import Settings
from .guard import parse_brief
from .schemas import Brief, BriefRejected, ImageBlocked
from .store import S3Store, get_json, put_json

JOB_ID_CHARS = set("0123456789abcdef")


def _resp(status: int, body: Any) -> dict[str, Any]:
    return {"statusCode": status, "headers": {"content-type": "application/json"}, "body": json.dumps(body)}


def _status(store, job_id: str, state: str, **extra: Any) -> None:
    put_json(store, f"jobs/{job_id}/status.json", {"job_id": job_id, "state": state, "updated": time.time(), **extra})


def api_handler(event: dict[str, Any], context: Any, *, store=None, lambda_client=None) -> dict[str, Any]:
    settings = Settings()
    store = store or S3Store(settings.bucket)
    method = event.get("requestContext", {}).get("http", {}).get("method", "")
    try:
        if method == "POST":
            raw = event.get("body") or ""
            if event.get("isBase64Encoded"):
                raw = base64.b64decode(raw).decode("utf-8")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                return _resp(400, {"error": "Body is not valid JSON"})
            brief = parse_brief(body)
            job_id = uuid.uuid4().hex[:12]
            _status(store, job_id, "queued", brief=asdict(brief))
            if lambda_client is None:
                import boto3

                lambda_client = boto3.client("lambda")
            lambda_client.invoke(
                FunctionName=os.environ["WORKER_FUNCTION"],
                InvocationType="Event",  # async: returns at once, the worker runs on its own
                Payload=json.dumps({"job_id": job_id, "brief": asdict(brief)}).encode(),
            )
            return _resp(202, {"job_id": job_id, "state": "queued", "poll": f"/jobs/{job_id}"})

        if method == "GET":
            job_id = (event.get("pathParameters") or {}).get("job_id", "")
            if not job_id or not set(job_id) <= JOB_ID_CHARS or len(job_id) != 12:
                return _resp(400, {"error": "Unknown job id"})
            if not store.exists(f"jobs/{job_id}/status.json"):
                return _resp(404, {"error": "Job not found"})
            status = get_json(store, f"jobs/{job_id}/status.json")
            if status["state"] != "done":
                return _resp(200, status)
            result = get_json(store, f"jobs/{job_id}/result.json")
            return _resp(200, summarize(result, store, settings.presign_seconds))
    except BriefRejected as e:
        return _resp(400, {"error": str(e)})
    return _resp(405, {"error": "Use POST /jobs or GET /jobs/{job_id}"})


def summarize(result: dict[str, Any], store, seconds: int) -> dict[str, Any]:
    rounds = []
    for r in result["rounds"]:
        c = r["critique"]
        rounds.append(
            {
                "round": r["index"],
                "prompt": r["plan"]["prompt"],
                "image_url": store.url(r["image_key"], seconds),
                "overall": c["overall"] if c else None,
                "missing": c["missing"] if c else None,
                "issues": c["issues"] if c else None,
            }
        )
    return {
        "job_id": result["job_id"],
        "state": "done",
        "passed": result["passed"],
        "stop_reason": result["stop_reason"],
        "best_image_url": store.url(result["best_image_key"], seconds),
        "rounds": rounds,
        "usage": result["usage"],
        "total_seconds": result["total_seconds"],
    }


def worker_handler(event: dict[str, Any], context: Any, *, agent=None) -> dict[str, Any]:
    agent = agent or build_agent()
    job_id = event["job_id"]
    brief = Brief(**event["brief"])
    _status(agent.store, job_id, "running")
    try:
        result = agent.run(brief, job_id=job_id, progress=lambda ev, data: print(json.dumps({"event": ev, **data})))
    except ImageBlocked as e:
        _status(agent.store, job_id, "failed", error=f"Image not generated: {e.reason}")
        return {"job_id": job_id, "state": "failed"}
    except FileNotFoundError as e:
        _status(agent.store, job_id, "failed", error=str(e))
        return {"job_id": job_id, "state": "failed"}
    except Exception as e:  # recorded for the caller, then re-raised so CloudWatch shows the trace
        _status(agent.store, job_id, "failed", error="Internal error, see CloudWatch logs")
        print(json.dumps({"event": "error", "job_id": job_id, "error": repr(e)}))
        raise
    _status(agent.store, job_id, "done", passed=result.passed)
    return {"job_id": job_id, "state": "done", "passed": result.passed}
