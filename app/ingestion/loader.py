"""
loader.py

Loads all company PDFs from data/raw_pdfs/{TICKER}/ into LangChain
Documents (one per page) and tags each page with metadata parsed from
the filename convention:

    {TICKER}_{TYPE}_{PERIOD}.pdf     e.g. TCS_CONCALL_Q2FY27.pdf

    ticker   -> "TCS"           (used to filter retrieval to one company)
    doc_type -> "CONCALL"       (see config.DOC_TYPES)
    period   -> "Q2FY27"
"""

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.config import RAW_PDFS_DIR, DOC_TYPES, STOCKS


def parse_filename(pdf_path: Path) -> dict:
    """Ticker comes from the parent folder (fallback: filename prefix)."""
    parts = pdf_path.stem.split("_")
    folder = pdf_path.parent.name.upper()
    ticker = folder if folder in STOCKS else parts[0].upper()

    doc_type = parts[1].upper() if len(parts) > 1 and parts[1].upper() in DOC_TYPES else "OTHER"
    period = "_".join(parts[2:]) if len(parts) > 2 else ""
    return {
        "ticker": ticker,
        "doc_type": doc_type,
        "doc_type_label": DOC_TYPES.get(doc_type, "Other document"),
        "period": period,
    }


def load_pdfs(pdf_dir: str = RAW_PDFS_DIR) -> list[Document]:
    pdf_dir_path = Path(pdf_dir)
    pdf_files = sorted(pdf_dir_path.rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {pdf_dir_path.resolve()}. "
            f"Put company PDFs in data/raw_pdfs/<TICKER>/ before running ingestion."
        )

    all_documents: list[Document] = []
    for pdf_path in pdf_files:
        meta = parse_filename(pdf_path)
        if meta["ticker"] not in STOCKS:
            print(f"[loader] WARNING: {pdf_path} - ticker '{meta['ticker']}' not in config.STOCKS, skipping")
            continue
        try:
            pages = PyPDFLoader(str(pdf_path)).load()
        except Exception as e:
            print(f"[loader] WARNING: could not read {pdf_path.name}: {e}")
            continue

        pages = [p for p in pages if p.page_content and p.page_content.strip()]
        for page in pages:
            page.metadata["source_file"] = pdf_path.name
            page.metadata.update(meta)

        all_documents.extend(pages)
        print(f"[loader] {meta['ticker']:<11} {meta['doc_type']:<8} {len(pages):>4} pages  {pdf_path.name}")

    print(f"[loader] total: {len(all_documents)} pages from {len(pdf_files)} PDFs")
    return all_documents


def list_documents(pdf_dir: str = RAW_PDFS_DIR) -> list[dict]:
    """Inventory of PDFs per ticker for the dashboard (no PDF parsing)."""
    out = []
    for p in sorted(Path(pdf_dir).rglob("*.pdf")):
        meta = parse_filename(p)
        out.append({"source_file": p.name, **meta})
    return out


if __name__ == "__main__":
    docs = load_pdfs()
    print(f"\nFirst document preview:\n{docs[0].page_content[:300]}")
    print(f"\nMetadata: {docs[0].metadata}")
