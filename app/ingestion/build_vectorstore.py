"""
build_vectorstore.py

Final ingestion stage. Takes chunked Documents, embeds them with Gemini's
embedding model, and persists them into a local Chroma index on disk.

This is a ONE-OFF SCRIPT - you run it once (or whenever your PDFs change),
not on every query. The retrieval nodes (built later) just open the
already-built index from disk.
"""
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import EMBEDDING_MODEL, CHROMA_DIR
from app.ingestion.loader import load_pdfs
from app.ingestion.chunker import chunk_documents
from dotenv import load_dotenv

import os
import pickle
import shutil
from langchain_community.retrievers import BM25Retriever
from app.config import BM25_INDEX_PATH
from app.config import bm25_tokenize

load_dotenv()

def load_and_chunk() -> list[Document]:
 
    pages = load_pdfs()
    chunks = chunk_documents(pages)

    return chunks



def build_vectorstore(chunks: list[Document]) -> Chroma:
   

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Wipe the old index so a rebuild always starts empty.
    if os.path.isdir(CHROMA_DIR):
        print(f"[build_vectorstore] removing existing index at {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    # Stable ids so re-adding a chunk overwrites instead of duplicating.
    ids = [
        f"{chunk.metadata.get('source_file')}:{chunk.metadata['chunk_id']}"
        for chunk in chunks
    ]

    print(f"[build_vectorstore] embedding {len(chunks)} chunks into Chroma...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=ids,
        persist_directory=CHROMA_DIR,
    )

    print(f"[build_vectorstore] done. Index saved to {CHROMA_DIR}")
    return vectorstore


def load_vectorstore() -> Chroma:
    """
    Opens an already-built Chroma index from disk WITHOUT re-embedding.
    This is what retrieval nodes (retrieve_direct.py etc.) will call later -
    they never call build_vectorstore() directly.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    return Chroma(                           
        persist_directory=CHROMA_DIR,         #This is the important design decision in this file: two separate functions, 
        embedding_function=embeddings,        #not one. build_vectorstore() re-embeds everything from scratch 
        )                                      # (expensive, run rarely). load_vectorstore() just opens the index 
                                              # that's already on disk (cheap, instant).




def build_bm25_index(chunks: list[Document]) -> BM25Retriever:
    

    bm25 = BM25Retriever.from_documents(chunks,preprocess_func=bm25_tokenize)

    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print(f"[build_bm25_index] BM25 index saved to {BM25_INDEX_PATH}")
    return bm25


def load_bm25_index() -> BM25Retriever:
    """
    Loads the pickled BM25 retriever from disk - instant, no PDF
    re-loading or re-chunking involved.
    """
    with open(BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)       


if __name__ == "__main__":

    chunks = load_and_chunk()

    vectorstore = build_vectorstore(chunks)
    build_bm25_index(chunks)

    # quick sanity check - run one similarity search right after building
    results = vectorstore.similarity_search("What is the main topic of this document?", k=2)
    print(f"\nSanity check - top result:\n{results[0].page_content[:300]}")
    print(f"\nMetadata: {results[0].metadata}")