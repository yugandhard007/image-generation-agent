# Architecture and design decisions

## Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API function
    participant W as Worker function
    participant L as Claude (Bedrock)
    participant M as Image model (Bedrock)
    participant S as S3 (private)
    C->>A: POST /jobs {brief, style, must_include, avoid}
    A->>A: validate brief (guard.py)
    A->>S: jobs/{id}/status.json = queued
    A-)W: async invoke (InvocationType=Event)
    A-->>C: 202 {job_id}
    W->>S: read style-reference/{style}.jpg
    W->>L: plan: brief -> prompt, negative prompt, checklist
    loop up to MAX_ROUNDS
        W->>M: prompt + negative prompt + reference picture (+ fixed seed)
        M-->>W: PNG (base64) or safety-filter reason
        W->>S: output-images/{id}/round-N.png
        W->>L: critique: image + brief + checklist -> scores, missing, revised prompt
        Note over W: stop if passed, no gain, or blocked
    end
    W->>S: jobs/{id}/result.json, status = done
    C->>A: GET /jobs/{id}
    A-->>C: status, scores, presigned links (1 h)
```

## Decisions

| Decision | Why | Trade-off |
|---|---|---|
| Fixed workflow (plan → generate → critique → refine), not a tool-choosing agent | The steps never change, so code control is cheaper, faster and testable | Less flexible for open-ended creative tasks |
| Async job API (202 + polling) | Up to 3 rounds take 30–60 s; API Gateway stops waiting at 30 s | Client has to poll; a webhook or WebSocket would be nicer |
| Same seed on every refinement round | Only the prompt changes, so a score change is caused by the prompt | Can lock in a bad composition; a "re-roll" round is a possible extension |
| Structured outputs for planner and critic | Replies always match the JSON schema; no regex parsing | Schema must stay simple (no numeric bounds enforced by the API, so the code clamps scores) |
| Checklist from `must_include` is never dropped by the planner | The critic always checks what the client asked for | A long checklist makes passing harder |
| Stop on no improvement (gain < 0.25) | Saves image calls when refinement stalls | May stop one round early on noisy critic scores |
| Blind pairwise judge in the eval | The critic grades its own revisions; a second call that sees both images in random order checks it | Same model family as the critic; human spot-checks still needed |
| Least-privilege IAM, private bucket, presigned links | No `AdministratorAccess` or `*FullAccess`; images are not public | `bedrock-mantle:CreateInference` resource is `*` until the model ARN is pinned |
| Async invoke with 0 retries, API throttling 1 req/s | Failed jobs are recorded, not retried silently; a public URL can't run up a bill | Raise limits for real traffic |
| `FakeJsonLLM` and `FakeProvider` | Tests and CI run in seconds with no AWS account | Fakes only check plumbing, not image quality |

## Failure handling

| Failure | Behaviour |
|---|---|
| Brief invalid | 400 before any model is called |
| Planner refuses or errors | Falls back to the brief as written, with a default negative prompt |
| Image model safety filter on round 0 | Job `failed` with the filter reason |
| Safety filter on a later round | Stops, keeps the best earlier image |
| Critic refuses or errors | Keeps the image, `stop_reason = critic_unavailable` |
| Reference picture missing | Job `failed`: "No reference picture for style …" |
| Anything else | Job `failed`, stack trace in CloudWatch |
