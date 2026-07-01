"""
utils/lab_parser.py

WHAT THIS FILE DOES:
Takes raw extracted text from a lab report (CBC/LFT/KFT/lipid/thyroid)
and sends it to Groq's LLM API with a structured prompt, asking it to
return a clean JSON array of parsed results.

WHY JSON MODE MATTERS HERE:
We need a predictable, parseable structure to render in Streamlit
(cards, tables, charts). Free-text LLM output would require fragile
regex parsing. Groq supports OpenAI-style JSON mode, so we ask the
model to return ONLY JSON and parse it directly.

MODEL CHOICE - IMPORTANT:
As of mid-2026, Groq deprecated llama-3.1-8b-instant and
llama-3.3-70b-versatile (the models most older tutorials use).
This code uses openai/gpt-oss-120b, Groq's current recommended
general-purpose model. If Groq deprecates this too by the time you
read this, check https://console.groq.com/docs/models and swap the
MODEL_NAME constant below - that's the only place it's defined.
"""

import os
import json
from groq import Groq

MODEL_NAME = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a medical report explainer. Given extracted lab report text, identify every test parameter present and return a JSON object with a "results" array. Each item in the array must have exactly these fields:

- parameter: test name (string)
- value: patient's result, as a number if possible (number or string)
- unit: unit of measurement (string)
- normal_range: reference range as printed on the report (string)
- status: one of "normal", "low", "high", or "unclear" if you cannot determine it confidently
- meaning: plain English explanation, 1-2 sentences, no jargon
- possible_causes: array of 2-3 possible causes ONLY if status is not "normal", otherwise empty array
- lifestyle_tips: array of 2-3 general lifestyle suggestions ONLY if status is not "normal", otherwise empty array
- specialist: recommended type of doctor to consult if abnormal, otherwise empty string

Rules:
- Respond with ONLY a JSON object. No markdown formatting, no code fences, no preamble or explanation text.
- If you cannot find any recognizable lab parameters in the text, return {"results": []}
- Do not diagnose any specific disease. Use general, cautious language for possible_causes.
- Do not guess at values you cannot find in the text - it is better to omit a parameter than to invent one.
"""


def get_groq_client() -> Groq:
    """
    Creates a Groq client using the API key from environment variables.
    Call load_dotenv() in your main app before this, or set the
    GROQ_API_KEY environment variable directly.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found in environment. "
            "Copy .env.example to .env and add your key."
        )
    return Groq(api_key=api_key)


def parse_lab_report(report_text: str) -> dict:
    """
    Sends report text to Groq, returns parsed dict like:
    {"results": [ {...}, {...} ]}

    Raises json.JSONDecodeError if the model somehow returns invalid
    JSON despite response_format - this is rare but should be caught
    by the calling code (e.g. show the user a retry button), not
    silently swallowed.

    IMPORTANT - max_completion_tokens and reasoning_effort:
    openai/gpt-oss-120b is a REASONING model - it spends tokens on
    internal "thinking" before writing the actual JSON answer, and
    those reasoning tokens count against the same output budget as
    the final response. Without max_completion_tokens set explicitly
    (Groq's param name - NOT the older "max_tokens"), a report with
    many parameters can get cut off mid-JSON-array: you'll get a
    perfectly valid-looking but INCOMPLETE result with no error
    thrown, because the truncation happens to land between array
    elements. This is exactly what happened in testing with a
    13-parameter report - only 10 came back, no exception raised.
    Setting reasoning_effort="low" also helps since this task
    (structured extraction) doesn't need deep reasoning - it leaves
    more of the token budget for the actual output.
    If you add even more parameters per report or a richer schema,
    raise max_completion_tokens further - 4096 covers reports with
    up to ~20-25 parameters comfortably, but watch for the same
    silent-truncation symptom (clean JSON, just missing trailing
    items) if you scale this up further.
    """
    client = get_groq_client()

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": report_text},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,  # low temperature - we want consistent extraction, not creativity
        max_completion_tokens=4096,  # IMPORTANT: see note below
        reasoning_effort="low",      # IMPORTANT: see note below
    )

    raw_output = completion.choices[0].message.content
    return json.loads(raw_output)


def chat_about_report(report_data: dict, conversation_history: list, user_question: str) -> str:
    """
    Phase 3 feature: "Chat with your report."

    Takes the already-parsed report JSON plus prior conversation turns,
    and answers a follow-up question grounded in that specific report.

    report_data: the dict returned by parse_lab_report()
    conversation_history: list of {"role": "user"/"assistant", "content": str}
    user_question: the new question to answer
    """
    client = get_groq_client()

    system_msg = (
        "You are answering questions about a specific lab report that has "
        "already been parsed. Here is the parsed report data:\n\n"
        f"{json.dumps(report_data, indent=2)}\n\n"
        "Answer the user's question using ONLY this data. Keep answers short "
        "(2-4 sentences), in plain English. If asked something not covered "
        "by this data, say so honestly rather than guessing. Always remind "
        "the user to discuss results with their doctor for medical decisions."
    )

    messages = [{"role": "system", "content": system_msg}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_question})

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.3,
        max_completion_tokens=1024,  # answers here are meant to be short (2-4 sentences)
        reasoning_effort="low",
    )

    return completion.choices[0].message.content