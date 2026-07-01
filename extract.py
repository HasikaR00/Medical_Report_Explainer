"""
utils/extract.py

WHAT THIS FILE DOES:
Takes an uploaded PDF or image file and returns plain text.

Two extraction paths:
1. Digital PDFs (text already embedded, e.g. exported from a hospital LIS
   system) -> PyMuPDF (`fitz`) pulls the text directly. Fast, accurate,
   no OCR needed.
2. Scanned PDFs or photographed reports (just pixels, no embedded text)
   -> falls back to Tesseract OCR via pytesseract.

WHY THIS MATTERS FOR YOUR PROJECT:
This is the most "real-world software engineering" part of the project -
handling messy, inconsistent input gracefully. A digital lab report PDF
and a phone photo of a printed report are completely different inputs.
Recruiters notice when a project actually handles that, instead of
assuming every file is a perfect PDF.

LIMITATION TO BE HONEST ABOUT (mention in your README):
OCR accuracy depends heavily on scan/photo quality. Low-light, angled,
or low-resolution images will produce garbled text, which then produces
garbled LLM output. This is a known, real limitation - not a bug.
"""

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts text from a PDF given as raw bytes (e.g. from a Streamlit
    file_uploader, which gives you an in-memory file, not a disk path).

    Returns the combined text of all pages. If a PDF has no embedded
    text at all (i.e. it's just scanned images inside a PDF wrapper),
    falls back to rendering each page as an image and running OCR on it.
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")

    text = ""
    for page in doc:
        text += page.get_text()

    # If embedded text extraction got nothing (or almost nothing),
    # this is very likely a scanned PDF -> OCR fallback.
    if len(text.strip()) < 20:
        text = _ocr_pdf_pages(doc)

    doc.close()
    return text


def extract_text_from_image(file_bytes: bytes) -> str:
    """
    Extracts text from a plain image file (JPG/PNG) using Tesseract OCR.
    Used when the user uploads a photo of a printed report instead of a PDF.
    """
    image = Image.open(io.BytesIO(file_bytes))
    return pytesseract.image_to_string(image)


def _ocr_pdf_pages(doc) -> str:
    """
    Internal helper: renders each PDF page to a high-res image and runs
    OCR on it. Used only when direct text extraction fails.

    We render at 2x zoom (200 DPI equivalent) because Tesseract accuracy
    drops sharply on low-resolution renders - this is the single biggest
    lever for OCR quality on scanned PDFs.
    """
    ocr_text = ""
    zoom_matrix = fitz.Matrix(2, 2)  # 2x zoom in both directions

    for page in doc:
        pix = page.get_pixmap(matrix=zoom_matrix)
        img_bytes = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_bytes))
        ocr_text += pytesseract.image_to_string(image) + "\n"

    return ocr_text


def extract_text(filename: str, file_bytes: bytes) -> str:
    """
    Main entry point - call this from the Streamlit app.
    Routes to the right extractor based on file extension.
    """
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif lower_name.endswith((".png", ".jpg", ".jpeg")):
        return extract_text_from_image(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}")