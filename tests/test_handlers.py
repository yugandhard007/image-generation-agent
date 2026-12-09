import json

from imagegen_agent.handlers import api_handler, worker_handler


class FakeLambda:
    def __init__(self):
        self.calls = []

    def invoke(self, **kw):
        self.calls.append(kw)


def post(body):
    return {"requestContext": {"http": {"method": "POST"}}, "body": json.dumps(body)}


def get(job_id):
    return {"requestContext": {"http": {"method": "GET"}}, "pathParameters": {"job_id": job_id}}


def test_post_then_worker_then_get(agent, monkeypatch):
    monkeypatch.setenv("WORKER_FUNCTION", "worker")
    lam = FakeLambda()
    r = api_handler(post({"brief": "a lighthouse", "must_include": ["lighthouse"]}), None, store=agent.store, lambda_client=lam)
    assert r["statusCode"] == 202
    job_id = json.loads(r["body"])["job_id"]
    assert lam.calls[0]["InvocationType"] == "Event"

    queued = json.loads(api_handler(get(job_id), None, store=agent.store)["body"])
    assert queued["state"] == "queued"

    worker_handler(json.loads(lam.calls[0]["Payload"]), None, agent=agent)
    done = json.loads(api_handler(get(job_id), None, store=agent.store)["body"])
    assert done["state"] == "done" and done["passed"] is True
    assert done["best_image_url"].endswith(f"{job_id}/round-1.png")
    assert [r["round"] for r in done["rounds"]] == [0, 1]


def test_bad_requests(agent, monkeypatch):
    monkeypatch.setenv("WORKER_FUNCTION", "worker")
    assert api_handler(post({"brief": ""}), None, store=agent.store, lambda_client=FakeLambda())["statusCode"] == 400
    bad_json = {"requestContext": {"http": {"method": "POST"}}, "body": "{nope"}
    assert api_handler(bad_json, None, store=agent.store, lambda_client=FakeLambda())["statusCode"] == 400
    assert api_handler(get("../../etc"), None, store=agent.store)["statusCode"] == 400
    assert api_handler(get("0123456789ab"), None, store=agent.store)["statusCode"] == 404
    assert api_handler({"requestContext": {"http": {"method": "DELETE"}}}, None, store=agent.store)["statusCode"] == 405


def test_worker_records_blocked_prompt(agent):
    out = worker_handler({"job_id": "abcabcabcabc", "brief": {"text": "blocked-by-filter"}}, None, agent=agent)
    assert out["state"] == "failed"
    status = json.loads(agent.store.get("jobs/abcabcabcabc/status.json"))
    assert status["state"] == "failed" and "Filter reason" in status["error"]
