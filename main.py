"""
app/main.py

WHAT THIS FILE DOES:
The Streamlit UI. This is the "front door" of the project - run this
with `streamlit run app/main.py` from the project root.

STRUCTURE OF THIS FILE:
1. Setup (env vars, page config, session state)
2. File upload + extraction + classification
3. Branch: lab report UI vs radiology report UI (deliberately different
   visual treatment - see the radiology section for why)
4. Chat-with-report feature
5. Voice summary feature (optional, lab reports only)

WHY EVERYTHING IS IN ONE FILE:
For a project this size, splitting the Streamlit UI itself across
multiple files adds navigation overhead without real benefit - all the
actual logic lives in utils/, this file is just wiring + layout. If you
extend this significantly (e.g. multi-page app), THEN split it using
Streamlit's native multi-page app structure (pages/ folder).
"""

import os
import sys
import json

import streamlit as st
from dotenv import load_dotenv

# Make utils/ importable when running `streamlit run app/main.py` from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.extract import extract_text
from utils.classify import classify_report, get_classification_confidence
from utils.lab_parser import parse_lab_report, chat_about_report
from utils.radiology import explain_radiology_report
from utils.risk_score import calculate_lab_wellness_score, collect_imaging_flags
from utils.rag import retrieve_context, format_context_for_prompt

load_dotenv()

st.set_page_config(page_title="MedReport AI", page_icon="🩺", layout="wide")

# --- Session state init ---
# Streamlit reruns the whole script on every interaction, so anything
# that needs to persist across reruns (parsed reports, chat history)
# must live in st.session_state, not as plain local variables.
if "lab_results" not in st.session_state:
    st.session_state.lab_results = []  # list of parsed lab report dicts
if "radiology_results" not in st.session_state:
    st.session_state.radiology_results = []  # list of explained radiology report dicts
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("🩺 MedReport AI")
st.caption(
    "Upload a lab report or imaging report to get a plain-English explanation. "
    "This tool explains report wording — it does not diagnose or replace your doctor."
)

# --- Sidebar: GROQ key check ---
with st.sidebar:
    st.header("Setup status")
    if os.environ.get("GROQ_API_KEY"):
        st.success("Groq API key loaded")
    else:
        st.error("GROQ_API_KEY not found. Copy .env.example to .env and add your key.")

    st.divider()
    st.caption(
        "Knowledge base: built from MedlinePlus (NLM) and a published "
        "Indian-population reference interval study. Run "
        "`python data/build_knowledge_base.py` before first use."
    )

# --- File upload ---
uploaded_file = st.file_uploader(
    "Upload a report (PDF, JPG, or PNG)", type=["pdf", "jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    file_bytes = uploaded_file.read()

    with st.spinner("Extracting text..."):
        try:
            report_text = extract_text(uploaded_file.name, file_bytes)
        except Exception as e:
            st.error(f"Could not extract text: {e}")
            st.stop()

    if len(report_text.strip()) < 10:
        st.warning(
            "Very little text was extracted from this file. If this is a "
            "scanned/photographed report, image quality may be too low for OCR."
        )
        st.stop()

    classification = get_classification_confidence(report_text)
    report_type = classification["classification"]

    with st.expander("Show extracted text & classification details"):
        st.text(report_text[:3000])
        st.caption(
            f"Classified as: **{report_type}** "
            f"(lab keyword score: {classification['lab_score']}, "
            f"radiology keyword score: {classification['radiology_score']})"
        )

    # --- LAB REPORT PIPELINE ---
    if report_type == "lab":
        st.subheader("📊 Lab Report Results")

        if st.button("Analyze lab report", type="primary"):
            with st.spinner("Analyzing with AI..."):
                try:
                    parsed = parse_lab_report(report_text)
                    results_list = parsed.get("results", [])
                    st.session_state.lab_results = results_list

                    # Sanity check: rough count of "Unit Normal-Range-ish"
                    # lines in the source text vs. parsed parameter count.
                    # Not exact, but catches gross truncation (e.g. half
                    # the report silently missing) without false-alarming
                    # on minor differences. See max_completion_tokens note
                    # in lab_parser.py for why this can happen.
                    likely_row_count = report_text.count("mg/dL") + report_text.count("g/dL") + \
                        report_text.count("U/L") + report_text.count("/uL") + \
                        report_text.count("uIU/mL") + report_text.count("%")
                    if likely_row_count > 0 and len(results_list) < likely_row_count * 0.6:
                        st.warning(
                            f"⚠️ The report text appears to contain more test values "
                            f"than were returned ({len(results_list)} parsed). The AI "
                            f"response may have been cut off. Try re-running the analysis."
                        )
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

        if st.session_state.lab_results:
            results = st.session_state.lab_results

            # Wellness score - shown prominently but clearly labeled as
            # non-diagnostic, per the honest-framing discussion.
            score_data = calculate_lab_wellness_score(results)
            if score_data["score"] is not None:
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.metric("Wellness Index", f"{score_data['score']}/100")
                with col2:
                    st.caption(score_data["note"])

            st.divider()

            # Render each parameter as a card
            for item in results:
                status = item.get("status", "unclear")
                status_emoji = {"normal": "✅", "low": "🔵", "high": "🔴", "unclear": "⚪"}.get(status, "⚪")

                with st.container(border=True):
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.markdown(f"**{status_emoji} {item.get('parameter', 'Unknown')}**")
                        st.write(f"{item.get('value', '?')} {item.get('unit', '')}  "
                                 f"(Normal: {item.get('normal_range', 'N/A')})")
                    with col2:
                        st.write(f"Status: **{status}**")

                    st.write(item.get("meaning", ""))

                    if status in ("low", "high"):
                        causes = item.get("possible_causes", [])
                        tips = item.get("lifestyle_tips", [])
                        if causes:
                            st.markdown("**Possible causes:** " + ", ".join(causes))
                        if tips:
                            st.markdown("**Lifestyle suggestions:** " + ", ".join(tips))
                        if item.get("specialist"):
                            st.caption(f"Consider consulting: {item['specialist']}")

            # --- RAG-grounded context for abnormal parameters ---
            abnormal_params = [r["parameter"] for r in results if r.get("status") in ("low", "high")]
            if abnormal_params:
                with st.expander("📚 Reference information (from knowledge base)"):
                    for param in abnormal_params:
                        context = retrieve_context(param, k=2)
                        if context:
                            st.markdown(f"**{param}**")
                            st.caption(format_context_for_prompt(context))
                        else:
                            st.caption(
                                f"No knowledge base context found for {param} - "
                                "run data/build_knowledge_base.py if you haven't yet."
                            )

            # --- Chat with report ---
            st.divider()
            st.subheader("💬 Ask about this report")
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            user_question = st.chat_input("e.g. Why is my hemoglobin low?")
            if user_question:
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                with st.spinner("Thinking..."):
                    answer = chat_about_report(
                        {"results": results}, st.session_state.chat_history[:-1], user_question
                    )
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()

    # --- RADIOLOGY REPORT PIPELINE ---
    else:
        st.subheader("🩻 Imaging Report Results")
        st.warning(
            "⚠️ Imaging reports require more careful interpretation. This "
            "summary restates the radiologist's own wording and is not a "
            "substitute for discussing results with your doctor.",
            icon="⚠️",
        )

        if st.button("Explain imaging report", type="primary"):
            with st.spinner("Analyzing with AI (strict mode)..."):
                try:
                    explained = explain_radiology_report(report_text)
                    st.session_state.radiology_results.append(explained)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

        if st.session_state.radiology_results:
            latest = st.session_state.radiology_results[-1]

            if latest.get("flagged_for_followup"):
                st.error(
                    f"⚠️ This report explicitly requests follow-up: "
                    f"{latest.get('followup_text', '')}",
                    icon="🚩",
                )

            st.markdown("### Plain-English Summary")
            st.write(latest.get("plain_summary", ""))

            with st.expander("Detailed findings (plain English)"):
                st.write(latest.get("findings_summary", ""))

            with st.expander("Original report impression (verbatim)"):
                st.text(latest.get("original_impression", ""))

            st.caption(
                "This is a plain-language summary of the report's own wording, "
                "not a medical interpretation. Discuss this report with the "
                "ordering doctor."
            )

# --- Imaging flags summary (shown regardless of current upload, if any exist) ---
if st.session_state.radiology_results:
    flags = collect_imaging_flags(st.session_state.radiology_results)
    if flags:
        st.sidebar.divider()
        st.sidebar.subheader("🚩 Imaging follow-ups to discuss")
        for flag in flags:
            st.sidebar.caption(f"- {flag['followup_text']}")