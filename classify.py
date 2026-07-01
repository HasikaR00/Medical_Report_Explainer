"""
utils/classify.py

WHAT THIS FILE DOES:
Looks at extracted report text and decides: is this a structured lab
report (CBC/LFT/KFT/lipid/thyroid - numeric values with ranges) or a
radiology report (MRI/CT - narrative findings + impression)?

WHY THIS EXISTS AS ITS OWN STEP:
The two report types need completely different prompts and completely
different UI treatment (see radiology.py and lab_parser.py). Guessing
wrong and running a lab-style prompt on an MRI report (or vice versa)
produces garbage output. This is a cheap, fast check that prevents that.

APPROACH:
Simple, explainable keyword scoring - no ML needed, no extra API call
spent on classification. This is intentional: a recruiter asking "why
not use the LLM to classify it too?" gives you a good answer to give:
keyword matching is free, instant, and deterministic, whereas spending
an LLM call on every upload just to decide which prompt to use next
is wasteful and adds latency for no real accuracy gain here, since the
section headers radiology reports use ("FINDINGS", "IMPRESSION") are
extremely reliable signals.
"""

LAB_KEYWORDS = [
    "hemoglobin", "haemoglobin", "wbc", "rbc", "platelet", "bilirubin",
    "creatinine", "urea", "cholesterol", "triglyceride", "tsh", "t3", "t4",
    "sgot", "sgpt", "alt", "ast", "hdl", "ldl", "hba1c", "glucose",
    "reference range", "normal range", "biological reference",
]

RADIOLOGY_KEYWORDS = [
    "findings:", "impression:", "mri", "ct scan", "computed tomography",
    "magnetic resonance", "contrast", "radiologist", "axial", "sagittal",
    "coronal", "hypodense", "hyperintense", "lesion", "disc bulge",
    "stenosis", "x-ray", "ultrasound", "sonography", "doppler",
]


def classify_report(text: str) -> str:
    """
    Returns "lab" or "radiology" based on keyword presence.

    If both score zero (unrecognized report type), defaults to "lab"
    since that pipeline is more conservative for plain numeric text,
    but the UI will still show low-confidence numbers as a flag.
    """
    lower_text = text.lower()

    lab_score = sum(1 for kw in LAB_KEYWORDS if kw in lower_text)
    radiology_score = sum(1 for kw in RADIOLOGY_KEYWORDS if kw in lower_text)

    if radiology_score > lab_score:
        return "radiology"
    return "lab"


def get_classification_confidence(text: str) -> dict:
    """
    Returns the raw scores too, so the UI can show the user *why* it
    classified the report the way it did - good for the "explainability"
    talking point in interviews.
    """
    lower_text = text.lower()
    lab_score = sum(1 for kw in LAB_KEYWORDS if kw in lower_text)
    radiology_score = sum(1 for kw in RADIOLOGY_KEYWORDS if kw in lower_text)

    return {
        "classification": "radiology" if radiology_score > lab_score else "lab",
        "lab_score": lab_score,
        "radiology_score": radiology_score,
    }