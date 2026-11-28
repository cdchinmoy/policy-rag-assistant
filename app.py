"""FastAPI web API for the RAG app.

Endpoints:
  POST /upload      upload one or more .md, .txt or .pdf files; each is saved and indexed
  POST /ask         ask a question; returns the answer and the sources used
  GET  /documents   list the uploaded documents and how many chunks each has

-------------------------------------------------------------------------------------------
FLOW: each HTTP request  ->  endpoint function  ->  rag.py  ->  JSON response
-------------------------------------------------------------------------------------------

  POST /upload  (form-data: files=@faq.md, files=@manual.pdf)
   '-- upload(files)
        |-- check every file first ........ type .md/.txt/.pdf, max 20 MB, not empty
        |                                   any problem -> 400 / 413, nothing is saved
        |-- for each file:
        |    |-- save to DOCS_DIR/<name> ... docs/faq.md (folder paths in the name removed)
        |    '-- rag.index_file(path) ...... read -> chunk -> store  (see rag.py FLOW 1)
        |         '-- error (damaged PDF) -> delete the file, 400
        '-- 200 [UploadResult(file="faq.md", chunks=8, warning=None), ...]

  POST /ask  ({"question": "Is parking free?", "top_k": 5})
   '-- ask(body: Question) ................ FastAPI checks the JSON first (empty -> 422)
        |-- rag.get_collection().count() .. 0 chunks -> 400 "Upload files first"
        |-- GROQ_API_KEY set? ............. no -> 503
        |-- rag.retrieve(question, top_k) . 5 closest chunks
        |-- rag.ask(question, hits) ....... LLM answer from those chunks (see rag.py FLOW 2)
        |    '-- error from Groq -> 502
        '-- 200 Answer(answer="Yes, parking is free ... [1]",
                       sources=[Source(source="faq.md", section="Is parking available?"), ...])

  GET /documents
   '-- documents()
        |-- rag.get_collection().get() .... count chunks per file in the index
        |-- list files in DOCS_DIR
        '-- 200 [{"file": "faq.md", "chunks": 8}, ...]

  GET /docs  (Swagger page in the browser)
   '-- openapi_with_file_pickers() ........ runs once; the result is cached
        |-- get_openapi() ................. FastAPI's normal API description
        '-- add_binary_format(schema) ..... adds "format": "binary" to file fields
                                            so Swagger shows a "Choose File" button
-------------------------------------------------------------------------------------------

Run it:
  uvicorn app:app --reload
Then open http://127.0.0.1:8000/docs to try the endpoints in your browser.

It uses the same folders as rag.py: docs/ and chroma_db/ by default, or set
RAG_DOCS_DIR and RAG_DB_DIR to use another document set.
"""
import os
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

import rag

MAX_FILE_MB = 20

app = FastAPI(title="Policy RAG API", description="Upload policy documents and ask questions about them.")


# ---------- request and response shapes ----------
# Purpose: the JSON body that POST /ask accepts; FastAPI checks it automatically
#          (for example an empty question is rejected with a 422 error).
# Example:
#   input:  {"question": "Can I bring my dog?"}
#   output: Question(question="Can I bring my dog?", top_k=5)    # top_k is filled in by default
#   input:  {"question": ""}
#   output: 422 error "String should have at least 1 character"
class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, examples=["Can I bring my dog to dinner?"])
    top_k: int = Field(rag.TOP_K, ge=1, le=10, description="How many chunks to send to the model")


# Purpose: one document passage used for an answer: which file and which section.
# Example:
#   {"source": "faq.md", "section": "Is parking available?"}
class Source(BaseModel):
    source: str
    section: str


# Purpose: the JSON that POST /ask returns: the answer text and the sources behind it.
# Example:
#   {"answer": "Yes, parking is free for patients (up to 2 hours) behind the building. [1]",
#    "sources": [{"source": "faq.md", "section": "Is parking available?"}, ...]}
class Answer(BaseModel):
    answer: str
    sources: list[Source]


# Purpose: the result for each uploaded file: its name, how many chunks were indexed,
#          and a warning if no text could be found in it.
# Example:
#   {"file": "faq.md", "chunks": 8, "warning": null}
#   {"file": "scan.pdf", "chunks": 0, "warning": "No text found. Scanned PDFs need OCR ..."}
class UploadResult(BaseModel):
    file: str
    chunks: int
    warning: str | None = None


# ---------- endpoints ----------
# Purpose: POST /upload - check the uploaded files (type, size, not empty), save them to the
#          documents folder and add them to the search index so they can be asked about.
# Example:
#   input:  curl -F "files=@docs/faq.md" -F "files=@manual.pdf" http://127.0.0.1:8000/upload
#   output: 200 [{"file": "faq.md", "chunks": 8, "warning": null},
#                {"file": "manual.pdf", "chunks": 152, "warning": null}]
#   input:  a file called notes.docx
#   output: 400 {"detail": "notes.docx: only .md, .txt and .pdf files are supported"}
@app.post("/upload", response_model=list[UploadResult])
def upload(files: list[UploadFile] = File(..., description=".md, .txt or .pdf files")):
    """Save each file to the documents folder and add it to the index.

    Uploading a file with the same name again replaces the old version.
    """
    # Check every file first, so a bad file doesn't leave the others half-done.
    checked = []
    for f in files:
        name = Path(f.filename or "").name  # drop any folder path sent by the client
        if Path(name).suffix.lower() not in rag.SUPPORTED:
            raise HTTPException(400, f"{name or 'file'}: only .md, .txt and .pdf files are supported")
        data = f.file.read(MAX_FILE_MB * 1024 * 1024 + 1)
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise HTTPException(413, f"{name}: file is larger than {MAX_FILE_MB} MB")
        if not data:
            raise HTTPException(400, f"{name}: file is empty")
        checked.append((name, data))

    rag.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, data in checked:
        path = rag.DOCS_DIR / name
        path.write_bytes(data)
        try:
            chunks = rag.index_file(path)
        except Exception as e:  # for example a damaged PDF
            path.unlink(missing_ok=True)
            raise HTTPException(400, f"{name}: could not read the file ({e})")
        warning = None if chunks else "No text found. Scanned PDFs need OCR before they can be searched."
        results.append(UploadResult(file=name, chunks=chunks, warning=warning))
    return results


# Purpose: POST /ask - find the most relevant chunks for the question and have the LLM
#          answer from them; returns clear errors if nothing is uploaded or the key is missing.
# Example:
#   input:  POST /ask  {"question": "Is parking free?"}
#   output: 200 {"answer": "Yes, parking is free for patients (up to 2 hours) ... [1]",
#                "sources": [{"source": "faq.md", "section": "Is parking available?"}, ...]}
#   output when nothing is uploaded yet:  400 {"detail": "No documents indexed yet. ..."}
#   output when GROQ_API_KEY is missing:  503 {"detail": "GROQ_API_KEY is not set on the server."}
@app.post("/ask", response_model=Answer)
def ask(body: Question):
    """Answer a question using only the uploaded documents."""
    if rag.get_collection().count() == 0:
        raise HTTPException(400, "No documents indexed yet. Upload files with POST /upload first.")
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(503, "GROQ_API_KEY is not set on the server.")

    hits = rag.retrieve(body.question, k=body.top_k)
    try:
        answer, sources = rag.ask(body.question, hits=hits)
    except Exception as e:
        raise HTTPException(502, f"The language model request failed: {e}")
    return Answer(answer=answer, sources=[Source(**s) for s in sources])


# Purpose: build the API description used by the Swagger page (/docs), fixed so the
#          upload form shows a "Choose File" button instead of a text box.
# Example:
#   input:  (no arguments; FastAPI calls it when /docs or /openapi.json is opened)
#   output: the API description as a dict, where the upload field now reads
#           {"type": "string", "contentMediaType": "application/octet-stream", "format": "binary"}
def openapi_with_file_pickers():
    """FastAPI describes uploaded files with the OpenAPI 3.1 field "contentMediaType", but
    Swagger UI only shows a file picker for the older "format": "binary". Without this,
    the /docs page shows a text box instead of a "Choose file" button.
    """
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)

    # Purpose: walk through the whole schema and mark every file field as "format": "binary".
    # Example:
    #   input:  {"files": {"items": {"type": "string", "contentMediaType": "application/octet-stream"}}}
    #   output: nothing is returned; the same dict is changed in place to
    #           {"files": {"items": {"type": "string", "contentMediaType": "application/octet-stream",
    #                                "format": "binary"}}}
    def add_binary_format(node):
        if isinstance(node, dict):
            if node.get("contentMediaType") == "application/octet-stream":
                node["format"] = "binary"
            for value in node.values():
                add_binary_format(value)
        elif isinstance(node, list):
            for value in node:
                add_binary_format(value)

    add_binary_format(schema)
    app.openapi_schema = schema
    return schema


app.openapi = openapi_with_file_pickers


# Purpose: GET /documents - show which files are uploaded and how many chunks each has,
#          so you can confirm an upload was indexed.
# Example:
#   input:  GET /documents
#   output: 200 [{"file": "faq.md", "chunks": 8}, {"file": "fees-and-payments.md", "chunks": 6}, ...]
@app.get("/documents")
def documents():
    """List the documents in the folder and how many chunks each has in the index."""
    metas = rag.get_collection().get(include=["metadatas"])["metadatas"]
    chunk_counts = Counter(m["source"] for m in metas)
    files = sorted(p.name for p in rag.DOCS_DIR.glob("*") if p.suffix.lower() in rag.SUPPORTED) \
        if rag.DOCS_DIR.exists() else []
    return [{"file": name, "chunks": chunk_counts.get(name, 0)} for name in files]
