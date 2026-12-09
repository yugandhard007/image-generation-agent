"""Demo UI: type a brief, watch the agent plan, draw, critique and refine.

    streamlit run app/streamlit_app.py
Tick "Offline" to try the flow with no AWS account (fake models).
"""
from __future__ import annotations

from dataclasses import replace

import streamlit as st

from imagegen_agent.agent import build_agent
from imagegen_agent.config import Settings
from imagegen_agent.guard import parse_brief
from imagegen_agent.schemas import BriefRejected, ImageBlocked

st.set_page_config(page_title="Image-generation agent", layout="wide")
st.title("Image-generation agent")
st.caption("Claude plans the prompt and reviews each image; a Stability model on Amazon Bedrock draws it.")

with st.sidebar:
    offline = st.toggle("Offline (fake models, no AWS)", value=False)
    rounds = st.slider("Max rounds", 1, 5, 3)
    pass_score = st.slider("Pass score", 5.0, 10.0, 8.0, 0.5)
    style = st.text_input("Style (reference picture name in S3)", "default")
    aspect = st.selectbox("Aspect ratio", ["1:1", "16:9", "9:16", "3:2", "2:3"])

brief_text = st.text_area("Brief", "A chai stall at night lit by fairy lights, steam rising from the glasses")
include = st.text_input("Must include (comma separated)", "fairy lights, steam")
avoid = st.text_input("Avoid (comma separated)", "text, watermark")

if st.button("Generate", type="primary"):
    settings = replace(Settings(), max_rounds=rounds, pass_score=pass_score)
    if offline:
        settings = replace(settings, llm_backend="fake", image_provider="fake", bucket="")
    agent = build_agent(settings)
    body = {
        "brief": brief_text,
        "style": style,
        "aspect_ratio": aspect,
        "must_include": [s.strip() for s in include.split(",") if s.strip()],
        "avoid": [s.strip() for s in avoid.split(",") if s.strip()],
    }
    try:
        brief = parse_brief(body)
    except BriefRejected as e:
        st.error(str(e))
        st.stop()

    with st.status("Working…", expanded=True) as status:
        def progress(event: str, data: dict) -> None:
            labels = {"planned": "Planned the prompt", "generated": "Image drawn", "critiqued": "Critique",
                      "blocked": "Blocked by the safety filter", "critic_unavailable": "Critic unavailable",
                      "done": "Done"}
            st.write(f"**{labels.get(event, event)}** · {data}")

        try:
            result = agent.run(brief, progress=progress)
        except (ImageBlocked, FileNotFoundError) as e:
            status.update(label="Failed", state="error")
            st.error(str(e))
            st.stop()
        status.update(label=f"Done: {result.stop_reason}", state="complete")

    cols = st.columns(len(result.rounds))
    for col, r in zip(cols, result.rounds):
        with col:
            star = " ★ best" if r.index == result.best_round else ""
            st.subheader(f"Round {r.index}{star}")
            st.image(agent.store.get(r.image_key), width="stretch")
            if r.critique:
                st.metric("Score", r.critique.overall)
                if r.critique.missing:
                    st.write("Missing: " + ", ".join(r.critique.missing))
                if r.critique.issues:
                    st.write("Issues: " + "; ".join(r.critique.issues))
            with st.expander("Prompt"):
                st.write(r.plan.prompt)
                st.caption("Negative: " + r.plan.negative_prompt)
    u = result.usage
    st.caption(f"{result.total_seconds} s · {u.image_calls} image calls · {u.llm_calls} Claude calls · "
               f"{u.input_tokens} in / {u.output_tokens} out tokens")
