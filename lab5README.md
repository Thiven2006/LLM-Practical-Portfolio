# Lab 5: RAG Architecture - University Knowledge Assistant

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name / Student ID:** [Add here]

## Objective
Build a Retrieval-Augmented Generation (RAG) app that answers questions from uploaded university PDFs.

## Tools
Python 3.12, LangChain, ChromaDB, Ollama, Streamlit, PyMuPDF
- **LLM:** `llama3.2:3b`
- **Embedding model:** `qwen3-embedding:0.6b`

## Setup (PowerShell)
```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install langchain langchain-community langchain-ollama langchain-chroma langchain-text-splitters chromadb streamlit pymupdf
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
python -c "import chromadb; print('ChromaDB installed successfully')"
pip freeze > requirements.txt
```
Check that Ollama is running at http://localhost:11434.

## Architecture
```
PDFs -> Load text -> Split into chunks -> Embed -> ChromaDB
Question -> Embed -> Retrieve top 4 chunks -> Prompt + LLM -> Answer with sources
```

## Code

### `ingest.py`
```python
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def get_db():
    return Chroma(persist_directory="chroma_db",
                  embedding_function=OllamaEmbeddings(model="qwen3-embedding:0.6b"))

def ingest(path, name):
    pages = PyMuPDFLoader(path).load()
    for p in pages:
        p.metadata["source"] = name
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
    if chunks:
        ids = [f"{name}-{i}" for i in range(len(chunks))]
        get_db().add_documents(chunks, ids=ids)
    return len(chunks)

if __name__ == "__main__":
    from pathlib import Path
    for f in Path("data").glob("*.pdf"):
        print(f.name, ingest(str(f), f.name), "chunks")
```

### `rag_pipeline.py`
```python
from langchain_ollama import ChatOllama
from ingest import get_db

llm = ChatOllama(model="llama3.2:3b", temperature=0)

def answer(question):
    docs = get_db().similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = ("Answer using only the context. If the answer is not there, say you do not know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    sources = sorted({f"{d.metadata['source']} (page {d.metadata['page'] + 1})" for d in docs})
    return llm.invoke(prompt).content, sources

if __name__ == "__main__":
    print(answer(input("Question: ")))
```

### `app.py` (task: upload multiple PDFs)
```python
import os, tempfile
import streamlit as st
from ingest import ingest
from rag_pipeline import answer

st.title("University Knowledge Assistant")
files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files and st.button("Process"):
    for f in files:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "upload.pdf")
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            st.write(f.name, ingest(path, f.name), "chunks added")

q = st.chat_input("Ask a question")
if q:
    st.chat_message("user").write(q)
    text, sources = answer(q)
    with st.chat_message("assistant"):
        st.write(text)
        st.caption("Retrieved from: " + ", ".join(sources))
```

## How to Run
```powershell
python ingest.py          # optional: loads PDFs from the data folder
python rag_pipeline.py    # test in the terminal
streamlit run app.py      # chat window
```

## Test Results
| Question | Expected answer | App answer | Correct? |
|---|---|---|---|
| [Add] | [Add] | [Add] | [Add] |

## Group Activity: Enhanced RAG
**Selected topic:** [Add your group's topic]

| Group | Topic |
|---|---|
| 1 | Hybrid retrieval and reranking |
| 2 | Context-aware / hierarchical RAG |
| 3 | Corrective and evidence-verified RAG |
| 4 | Knowledge graph RAG |
| 5 | Multilingual university RAG |

Deliverables: working enhanced app, architecture diagram, source code and setup instructions, evaluation dataset, baseline comparison, technical report and live demonstration.

## Limitations
- Fixed-size chunks can split related information.
- Top-k vector search can miss exact academic terms.
- Scanned PDFs without a text layer are not read.
- A small local model can still give wrong answers.
