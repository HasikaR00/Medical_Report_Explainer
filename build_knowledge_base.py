"""
data/build_knowledge_base.py

WHAT THIS FILE DOES:
Builds the RAG knowledge base your app retrieves from. Run this ONCE
before starting the Streamlit app (it saves a FAISS index to disk).

IMPORTANT - READ THIS BEFORE YOU PUT "RAG OVER WHO/ICMR GUIDELINES" ON
YOUR RESUME:

When researching this, I checked what's actually downloadable for free,
legally, in a script. Here's what I found, and why the knowledge base
below is built the way it is:

1. MedlinePlus (U.S. National Library of Medicine) DOES have a real,
   free, public search API (https://wsearch.nlm.nih.gov/ws/query) that
   returns plain-language health topic content, including lab test
   explanations. This script uses it for real - no fabrication.

2. "ICMR normal reference ranges" as a single downloadable PDF does
   NOT exist as a clean public file. ICMR's actual population-specific
   reference-interval work (called TERIIP) is an active, multi-year
   research study - not a published lookup table you can fetch.
   The reference ranges below are instead taken from a published,
   peer-reviewed study on Indian reference intervals (cited inline),
   which is the honest version of what your original plan was reaching
   for. Cite it by name in your README and demo, don't say "ICMR
   guidelines" - say "published Indian-population reference interval
   study" - that's both more accurate and, frankly, sounds more
   rigorous in an interview.

3. WHO does publish real guideline PDFs, but they're scattered across
   many individual disease/topic pages with no single bulk-download
   endpoint. For an MVP, hand-pick 2-3 WHO PDFs relevant to your most
   common report types (e.g. WHO anemia guidance, WHO diabetes
   guidance) and drop them in data/raw_pdfs/ yourself - the script
   below will pick up and index anything you put in that folder.

HOW TO USE:
1. (Optional) Manually download 2-3 relevant WHO guideline PDFs and
   place them in data/raw_pdfs/
2. Run: python data/build_knowledge_base.py
3. This creates data/vectorstore/ - your app loads from there.
"""

import os
import json
import requests
import xml.etree.ElementTree as ET

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PDF_DIR = os.path.join(BASE_DIR, "raw_pdfs")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")
CURATED_RANGES_PATH = os.path.join(BASE_DIR, "knowledge_base", "indian_reference_ranges.json")

MEDLINEPLUS_API = "https://wsearch.nlm.nih.gov/ws/query"

# Lab parameters we want plain-language background info for.
# Feel free to extend this list.
LAB_TOPICS = [
    "hemoglobin blood test",
    "complete blood count",
    "liver function test",
    "kidney function test creatinine",
    "lipid profile cholesterol",
    "thyroid stimulating hormone TSH",
    "blood glucose HbA1c",
]


def fetch_medlineplus_topic(query: str) -> list[Document]:
    """
    Hits the real MedlinePlus search API and returns the result snippets
    as LangChain Document objects, ready to embed.

    This is a genuine external API call - no scraping, no fabrication.
    MedlinePlus's terms ask that you credit them, which we do in the
    metadata and should also do in your README/UI footer.
    """
    params = {
        "db": "healthTopics",
        "term": query,
        "retmax": 3,
    }
    response = requests.get(MEDLINEPLUS_API, params=params, timeout=10)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    docs = []

    for doc_elem in root.findall(".//document"):
        title_elem = doc_elem.find('.//content[@name="title"]')
        snippet_elem = doc_elem.find('.//content[@name="snippet"]')
        url = doc_elem.get("url", "")

        # IMPORTANT: MedlinePlus wraps matched query terms in nested
        # <span class="qt0">...</span> tags inside title/snippet content.
        # Using .text alone only grabs text BEFORE the first nested span
        # and silently drops everything after it (or returns None
        # entirely if the span comes first). itertext() walks the full
        # text including inside child tags, which is what we actually want.
        title = "".join(title_elem.itertext()).strip() if title_elem is not None else query
        snippet = "".join(snippet_elem.itertext()).strip() if snippet_elem is not None else ""

        if snippet:
            docs.append(Document(
                page_content=f"{title}: {snippet}",
                metadata={"source": "MedlinePlus", "url": url, "topic": query}
            ))

    return docs


def load_curated_reference_ranges() -> list[Document]:
    """
    Loads the hand-curated Indian-population reference range data
    (see data/knowledge_base/indian_reference_ranges.json).

    This file is small and hand-written by you with real citations -
    see that file's header comment for the source study. This is more
    honest than pretending to auto-download something that isn't
    actually downloadable.
    """
    if not os.path.exists(CURATED_RANGES_PATH):
        print(f"  ! No curated ranges file found at {CURATED_RANGES_PATH}, skipping.")
        return []

    with open(CURATED_RANGES_PATH, "r") as f:
        ranges = json.load(f)

    docs = []
    for entry in ranges:
        content = (
            f"{entry['parameter']}: Indian-population reference range is "
            f"{entry['range']} {entry['unit']}. Source: {entry['source']}."
        )
        docs.append(Document(
            page_content=content,
            metadata={"source": entry["source"], "parameter": entry["parameter"]}
        ))
    return docs


def load_pdfs_from_folder() -> list[Document]:
    """
    Loads and chunks any PDFs you've manually placed in data/raw_pdfs/
    (e.g. WHO guideline documents you downloaded yourself).
    """
    if not os.path.isdir(RAW_PDF_DIR):
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    all_docs = []

    pdf_files = [f for f in os.listdir(RAW_PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"  ! No PDFs found in {RAW_PDF_DIR}. Add WHO guideline PDFs there if you want them indexed.")
        return []

    for filename in pdf_files:
        path = os.path.join(RAW_PDF_DIR, filename)
        loader = PyPDFLoader(path)
        pages = loader.load()
        chunks = splitter.split_documents(pages)
        all_docs.extend(chunks)
        print(f"  - Indexed {len(chunks)} chunks from {filename}")

    return all_docs


def main():
    print("Building knowledge base...")

    all_documents = []

    print("\n1. Fetching MedlinePlus lab test explanations (live API call)...")
    for topic in LAB_TOPICS:
        try:
            docs = fetch_medlineplus_topic(topic)
            all_documents.extend(docs)
            print(f"  - '{topic}': {len(docs)} entries")
        except requests.RequestException as e:
            print(f"  ! Failed to fetch '{topic}': {e}")

    print("\n2. Loading curated Indian-population reference ranges...")
    curated_docs = load_curated_reference_ranges()
    all_documents.extend(curated_docs)
    print(f"  - {len(curated_docs)} entries loaded")

    print("\n3. Loading any WHO/manual PDFs from data/raw_pdfs/...")
    pdf_docs = load_pdfs_from_folder()
    all_documents.extend(pdf_docs)

    if not all_documents:
        print("\nNo documents collected - knowledge base would be empty. Aborting.")
        return

    print(f"\nTotal documents to embed: {len(all_documents)}")
    print("Loading embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(all_documents, embeddings)

    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"\nDone. Vector store saved to {VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()