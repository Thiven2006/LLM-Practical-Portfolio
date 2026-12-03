from pathlib import Path
import hashlib
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION = "university_knowledge"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore():
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
    )


def ingest_pdf(uploaded_file):
    """Save and index a PDF uploaded through Streamlit."""
    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    filename = Path(uploaded_file.name).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    existing = vectorstore.get(where={"file_hash": file_hash}, limit=1)
    if existing["ids"]:
        return f"Already indexed: {filename}"

    pdf_path.write_bytes(pdf_bytes)

    try:
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )
        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        chunk_ids = [f"{file_hash}_{i}" for i in range(len(chunks))]

        vectorstore.add_documents(documents=chunks, ids=chunk_ids)

        return f"Successfully indexed {filename} ({len(chunks)} chunks)"

    except Exception:
        partial = vectorstore.get(where={"file_hash": file_hash})
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])
        pdf_path.unlink(missing_ok=True)
        raise


def list_documents():
    """Return the PDFs stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))


def delete_document(saved_name):
    """Remove a PDF and all its chunks from Chroma and the data folder."""
    vs = get_vectorstore()
    found = vs.get(where={"source": saved_name})

    if found["ids"]:
        vs.delete(ids=found["ids"])

    (DATA_DIR / saved_name).unlink(missing_ok=True)