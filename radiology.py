"""
utils/radiology.py

WHAT THIS FILE DOES:
Handles MRI/CT/X-ray/ultrasound report text - a fundamentally different
and higher-stakes task than the lab parser. See section_splitter below
and the system prompt for why this is NOT just "lab_parser.py for scans."

READ THIS BEFORE DEMOING THIS FEATURE TO ANYONE:
This module explains a radiology report's OWN WORDING in plain English.
It does NOT interpret images, does NOT add clinical judgment, and does
NOT tell the user how serious a finding is beyond what the report
itself says. If you find yourself wanting this to "say more" or "be
more helpful" by adding interpretation - don't. That's the entire
point of the guardrails below. Say this explicitly in your README,
your demo script, and if asked in an interview.
"""

import os
import re
import json
from groq import Groq

MODEL_NAME = "openai/gpt-oss-120b"

# Phrases that indicate a report is explicitly asking for further
# action. Used for the flagged_for_followup feature - a simple,
# transparent keyword check that complements (not replaces) the LLM's
# own JSON field of the same name, as a sanity-check cross-reference.
FOLLOWUP_PHRASES = [
    "recommend follow-up", "recommend followup", "recommended follow-up",
    "correlate clinically", "cannot rule out", "cannot exclude",
    "further evaluation", "further investigation", "advised to follow up",
    "suggest follow-up", "repeat imaging", "repeat scan", "clinical correlation",
    "biopsy recommended", "consult", "referred to",
]

RADIOLOGY_SYSTEM_PROMPT = """You are explaining a radiology report (MRI/CT/X-ray/ultrasound) in plain English for a patient.

STRICT RULES - these override any other instinct to be more "helpful":
1. Only restate what the report says. Never add a diagnosis, severity judgment, or likelihood the report doesn't explicitly state.
2. Preserve all hedging language from the original ("cannot rule out", "likely", "recommend follow-up", "correlate clinically") - translate it to plain English, never strip it or make it sound more certain than the original.
3. If the report recommends follow-up, correlation, or further testing, that recommendation MUST appear in your output, with unchanged urgency - never soften or omit it.
4. Do NOT speculate on causes, prognosis, or next steps beyond what is explicitly written in the report.
5. Do NOT use words implying severity ("serious", "dangerous", "mild", "minor") unless the report itself uses that word.

Return ONLY a JSON object with this exact structure:
{
  "plain_summary": "2-4 sentence plain-English restatement of the IMPRESSION section",
  "findings_summary": "plain-English restatement of the FINDINGS section, can be longer/more detailed",
  "flagged_for_followup": true or false (true if the report explicitly recommends any follow-up/correlation/further testing),
  "followup_text": "the exact follow-up recommendation if flagged_for_followup is true, otherwise empty string",
  "original_impression": "verbatim copy of the original impression text, unmodified"
}

No markdown, no code fences, no preamble - JSON only."""


def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment.")
    return Groq(api_key=api_key)


def split_radiology_sections(text: str) -> dict:
    """
    Splits raw radiology report text into FINDINGS and IMPRESSION
    sections using the headers radiologists conventionally use.

    Returns {"findings": str, "impression": str}. If a section isn't
    found, returns an empty string for it rather than crashing - some
    reports only have one section, or use slightly different headers
    (e.g. "CONCLUSION" instead of "IMPRESSION" - you may want to add
    that as a fallback pattern if you see it in real sample reports).
    """
    findings_match = re.search(
        r"FINDINGS\s*:(.*?)(?=IMPRESSION\s*:|CONCLUSION\s*:|$)",
        text, re.DOTALL | re.IGNORECASE
    )
    impression_match = re.search(
        r"(?:IMPRESSION|CONCLUSION)\s*:(.*)",
        text, re.DOTALL | re.IGNORECASE
    )

    return {
        "findings": findings_match.group(1).strip() if findings_match else "",
        "impression": impression_match.group(1).strip() if impression_match else "",
    }


def check_followup_keywords(text: str) -> bool:
    """
    Simple, transparent keyword check for follow-up language.
    This is intentionally separate from the LLM's own flagged_for_followup
    field - if they disagree, that's worth surfacing in the UI as a
    "double check this one" signal rather than silently trusting just
    the LLM's judgment.
    """
    lower_text = text.lower()
    return any(phrase in lower_text for phrase in FOLLOWUP_PHRASES)


def explain_radiology_report(report_text: str) -> dict:
    """
    Main entry point. Splits sections, sends to LLM with strict prompt,
    cross-checks the LLM's follow-up flag against a keyword check, and
    returns a dict ready for the UI to render.
    """
    sections = split_radiology_sections(report_text)
    client = get_groq_client()

    # If section splitting found nothing, fall back to sending the
    # whole text - some reports don't use clean headers.
    text_for_llm = report_text
    if sections["findings"] or sections["impression"]:
        text_for_llm = (
            f"FINDINGS:\n{sections['findings']}\n\n"
            f"IMPRESSION:\n{sections['impression']}"
        )

    # IMPORTANT - max_completion_tokens and reasoning_effort:
    # See the matching note in lab_parser.parse_lab_report() - same
    # reasoning-model truncation risk applies here, and arguably matters
    # MORE in this file: a silently truncated "original_impression" could
    # drop the exact follow-up sentence this whole module exists to catch.
    # 2048 covers a long radiology report comfortably with margin to spare.
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": RADIOLOGY_SYSTEM_PROMPT},
            {"role": "user", "content": text_for_llm},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,  # very low - this is the highest-stakes prompt in the app
        max_completion_tokens=2048,
        reasoning_effort="low",
    )

    result = json.loads(completion.choices[0].message.content)

    # Cross-check: if our independent keyword scan disagrees with the
    # LLM's self-reported flag, trust the keyword scan (it's more
    # conservative and can't be "talked out of" flagging something).
    keyword_flag = check_followup_keywords(report_text)
    if keyword_flag and not result.get("flagged_for_followup"):
        result["flagged_for_followup"] = True
        result["followup_text"] = result.get("followup_text") or (
            "This report contains language that typically indicates a "
            "follow-up recommendation. Please review the original report "
            "text carefully and discuss with your doctor."
        )
        result["_flag_source"] = "keyword_override"  # for debugging/demo transparency
    else:
        result["_flag_source"] = "llm"

    result["sections_found"] = bool(sections["findings"] or sections["impression"])
    return result