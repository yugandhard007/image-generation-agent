# Image-generation agent on AWS Bedrock

An image generator that checks its own work. Claude turns a short brief into a precise prompt, a Stability AI model on Amazon Bedrock draws it, then Claude **looks at the image**, scores it against the brief, lists what is missing and rewrites the prompt. The loop repeats until the image passes, stops improving, or hits the round limit, and returns the best image.

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

**Why:** a one-shot prompt → image call often misses part of the brief (a count, a position, an object that "must be there"). Marketing and content teams then regenerate by hand. This agent does that review step automatically and reports why an image passed or failed.

![CI](https://github.com/yugandhard007/image-generation-agent/actions/workflows/ci.yml/badge.svg)

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /jobs| API[API Lambda<br/>validate + queue]
    API -->|202 job_id| C
    API -.->|async invoke| W[Worker Lambda]
    C -->|GET /jobs/id| API
    subgraph Agent loop in the worker
        P[Planner<br/>Claude] --> G[Image model<br/>Stability on Bedrock]
        G --> K[Critic<br/>Claude sees the image]
        K -->|revised prompt| G
    end
    W --> P
    S[(S3, private<br/>style pictures, images,<br/>job records)]
    G --> S
    K --> S
    API -->|presigned links| S
```

| Step | What happens |
|---|---|
| Plan | Claude (Claude in Amazon Bedrock) writes the prompt, negative prompt, a style-fidelity value and a 3–6 item visual checklist. Every `must_include` item stays on the checklist. |
| Generate | Stable Image Style Guide draws the prompt in the style of a reference picture you choose (`style: "starry-night"` → `style-reference/starry-night.jpg`). Text-to-image providers (SD 3.5, Nova Canvas) plug in behind the same interface. |
| Critique | Claude scores subject, composition, style, quality and brief fit (0–10), lists missing checklist items and defects, and writes a better prompt. |
| Refine | Same seed, new prompt, so a score change comes from the prompt. Stops on pass (score ≥ 8 and nothing missing), on a gain under 0.25, or after 3 rounds. |

Design decisions and failure handling: [docs/architecture.md](docs/architecture.md).

## Evaluation

[`evals/briefs.jsonl`](evals/briefs.jsonl) holds 20 briefs built to stress the usual failure modes: exact counts ("exactly three red apples"), positions ("cat on the left"), negation ("no people anywhere"), small required objects, and food, product and travel scenes.

Round 0 of each run is what a plain one-shot pipeline would return, so every brief gives a paired comparison:

| Metric | One shot (round 0) | Agent (best round) |
|---|---|---|
| Pass rate | _pending first Bedrock run_ | _pending_ |
| Checklist coverage | _pending_ | _pending_ |
| Critic score (0–10) | _pending_ | _pending_ |
| Blind pairwise win rate (agent vs one shot) | | _pending_ |
| Mean rounds · latency p50 / p95 · image calls per brief | | _pending_ |

The critic grades its own revisions, so the eval adds a **blind pairwise judge**: a separate Claude call sees the first and final image in random order and picks the better fit. The offline test suite checks that a judge with pure position bias cannot produce a perfect win rate.

```bash
imagegen eval --out evals/results/2026-12-xx-style-guide   # ~20 briefs × up to 3 rounds
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,demo]"

# 1. No AWS account needed: fake Claude, fake image model
imagegen --offline run "a red tram crossing a stone bridge in the rain" --include "red tram"
pytest -q

# 2. Real models (AWS credentials in your profile, us-west-2, Bedrock model access for
#    Stable Image Style Guide and Claude enabled in the console)
export AWS_REGION=us-west-2
imagegen style-add starry-night ./starry-night.jpg          # any JPG/PNG whose look you like
imagegen run "a chai stall at night lit by fairy lights" --style starry-night \
  --include "fairy lights" --include "steam rising from tea glasses" --avoid text

# 3. Demo UI
streamlit run app/streamlit_app.py
```

Use the Claude API instead of Bedrock for the planner and critic with `LLM_BACKEND=anthropic` (`ant auth login`, or set `ANTHROPIC_API_KEY`). Settings are environment variables; see [.env.example](.env.example).

## Deploy (AWS SAM)

```bash
sam build -t infra/template.yaml
sam deploy --guided            # region us-west-2
aws s3 cp starry-night.jpg s3://<Bucket output>/style-reference/default.jpg
```

```bash
API=<ApiUrl output>
curl -s -X POST "$API/jobs" -H "Content-Type: application/json" \
  -d '{"brief": "a lighthouse on a cliff at sunset", "must_include": ["sailboat in the bottom right"]}'
# {"job_id": "3f9c0a1b2c4d", "state": "queued", "poll": "/jobs/3f9c0a1b2c4d"}
curl -s "$API/jobs/3f9c0a1b2c4d"
# {"state": "done", "passed": true, "best_image_url": "https://…presigned…", "rounds": [...], "usage": {...}}
```

The template creates a private, encrypted bucket with 30-day expiry, two functions with least-privilege roles (only Stability/Nova image models and Claude, only the bucket prefixes each function needs), an HTTP API throttled to 1 request/second, and async invocation with no automatic retries so failed jobs are not silently re-billed.

The original `{"message": "..."}` request body is still accepted.

## Project layout

```
src/imagegen_agent/
  agent.py            plan → generate → critique → refine loop
  planner.py          planner and critic calls, scoring
  prompts.py          system prompts and JSON schemas
  llm.py              Claude (Bedrock or Claude API) with structured outputs; offline fake
  image_providers.py  Style Guide, SD 3.5, Nova Canvas, fake
  handlers.py         Lambda entry points (async job API)
  guard.py            brief validation
  store.py            S3 or local folder, presigned links
  evaluate.py         eval runner, pairwise judge, Markdown report
  cli.py              `imagegen run | eval | style-add`
infra/template.yaml   AWS SAM
app/streamlit_app.py  demo UI
evals/briefs.jsonl    20-brief eval set
tests/                34 offline tests (no AWS)
```

## Limitations and next steps

- The critic is a model, not a person. Next: label 50 images by hand and measure critic agreement (true/false positive rates) before trusting the pass rate.
- Counting and left/right placement are hard for diffusion models; the loop helps but cannot always fix them. Region-level editing (inpaint) for the missing item is the next step.
- Polling is simple but chatty; a WebSocket or webhook would push the result.
- Cost per image depends on rounds used; the eval reports image calls and Claude tokens per brief so cost can be read off the current Bedrock price list.

## Background

This began from the common serverless pattern of API Gateway → Lambda → a Stability model on Bedrock → S3, which returns one image per prompt with no quality check. Everything here is written from scratch on top of that idea: the Claude planner and vision critic, the refine loop with stopping rules, the async job API, multiple image providers, input validation, least-privilege infrastructure as code, the 20-brief eval with a blind pairwise judge, the tests and CI, and the demo UI.

## License

MIT
