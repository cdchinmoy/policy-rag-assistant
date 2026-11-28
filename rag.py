"""Minimal local RAG for policy / FAQ documents.

How it works:
  1. ingest: read the documents, split them into small chunks, store them in ChromaDB.
     ChromaDB turns each chunk into an embedding (a list of numbers) on your machine.
  2. ask: find the 5 chunks closest to the question, then ask the LLM (Groq) to answer
     using only those chunks.

-------------------------------------------------------------------------------------------
FLOW 1: INGEST  (python rag.py ingest)  -  files on disk  ->  chunks in ChromaDB
-------------------------------------------------------------------------------------------

  ingest()
   |
   |-- get_collection(reset=True) .................. empty ChromaDB collection "policies"
   |
   '-- for each .md / .txt / .pdf file in DOCS_DIR (sorted by name):
        |
        |-- content_hash(bytes) .................... SHA-256 fingerprint of the file
        |    '-- seen before in this run? .......... yes -> skip: "Skipped faq-copy.md:
        |                                                   same content as faq.md"
        index_file(path, col)
         |
         |-- content_hash(bytes) ................... stored with every chunk as "sha256"
         |
         |-- read_sections(path) ................... file  ->  [(section_name, text), ...]
         |    |
         |    |-- .md  -> read_markdown(path)
         |    |             '-- add_section()        one section per '#' heading
         |    |
         |    |-- .pdf -> read_pdf(path)
         |    |             |-- lines_on_most_pages()   find running header / footer lines
         |    |             |-- is_contents_page()      skip table-of-contents pages
         |    |             |-- is_noise()              drop headers, page numbers, blanks
         |    |             '-- save() -> add_section() one section per "CHAPTER" / "4.4 ..."
         |    |
         |    '-- .txt -> the whole file is one section
         |
         |-- for each section:  chunk_text(text) ... text  ->  ["chunk 1", "chunk 2", ...]
         |                        |-- split_into_sentences()   text -> sentences
         |                        |-- cut_long_sentence()      cut sentences over 900 chars
         |                        '-- last_sentences()         200-char overlap between chunks
         |
         |-- col.delete(source = file name) ........ remove old chunks of this file (only after
         |                                           reading worked, so a bad file keeps the old one)
         |
         '-- col.add(ids, texts, metadata) ......... ChromaDB embeds and stores every chunk

  Data at each step (example: docs/faq.md):
    file            docs/faq.md
    fingerprint     "3f1a9c...e2"  (SHA-256 of the file's bytes)
    sections        [("Is parking available?", "Free parking is available behind ..."), ...]
    chunks          ["Free parking is available behind the building ...", ...]
    stored chunk    id "faq.md-5"
                    text "Is parking available?\\nFree parking is available behind ..."
                    metadata {"source": "faq.md", "section": "Is parking available?",
                              "sha256": "3f1a9c...e2"}

  Duplicate-check helpers (used by app.py's upload):
    content_hash(data)       bytes      -> "3f1a9c...e2"
    file_with_hash(sha256)   fingerprint -> "faq.md" or None   (is this content indexed?)
    hash_of_file(name)       "faq.md"    -> "3f1a9c...e2" or None
    chunk_count(name)        "faq.md"    -> 8

-------------------------------------------------------------------------------------------
FLOW 2: ASK  (python rag.py ask "question")  -  question  ->  answer + sources
-------------------------------------------------------------------------------------------

  ask(question)
   |
   |-- retrieve(question) ................. question -> 5 closest chunks
   |    '-- get_collection().query()        ChromaDB embeds the question and compares it
   |                                        with every stored chunk
   |
   |-- build the context text:              [1] (faq.md, Is parking available?)
   |                                        Free parking is available behind ...
   |                                        [2] (...)
   |
   '-- Groq LLM (SYSTEM_PROMPT + context + question)
        '-- returns ("Yes, parking is free ... [1]",
                     [{"source": "faq.md", "section": "Is parking available?"}, ...])

  Who calls these from outside:
    eval.py  ->  rag.ingest(), rag.retrieve(), rag.ask()
    app.py   ->  rag.content_hash(), file_with_hash(), hash_of_file(), chunk_count(),
                 index_file()  (POST /upload);  rag.retrieve() + rag.ask()  (POST /ask)
-------------------------------------------------------------------------------------------

Usage:
    python rag.py ingest               # index everything in ./docs
    python rag.py ask "your question"  # ask a question

To use another set of documents, set both folders, for example:
    RAG_DOCS_DIR=restaurant_docs RAG_DB_DIR=chroma_db_restaurant_docs python rag.py ingest
"""
import hashlib
import os
import pathlib
import re
import sys
from collections import Counter

import chromadb
from groq import Groq
from pypdf import PdfReader

# ---------- settings ----------
DOCS_DIR = pathlib.Path(os.environ.get("RAG_DOCS_DIR", "docs"))   # where the documents are
DB_DIR = os.environ.get("RAG_DB_DIR", "chroma_db")                 # where the index is saved
COLLECTION = "policies"
MODEL = "openai/gpt-oss-120b"  # check console.groq.com/docs/models for current model IDs
TOP_K = 5                      # how many chunks to send to the LLM

# The embedding model (all-MiniLM-L6-v2) only reads the first 256 tokens of a chunk,
# so chunks must stay under about 1,000 characters or the rest is ignored.
CHUNK_CHARS = 900
OVERLAP_CHARS = 200            # repeat up to this much text from the end of the previous chunk

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
Rules:
- If the context does not contain the answer, say you don't know and suggest contacting a person. Do not guess.
- For rules, fees, deadlines and procedures, quote the policy wording instead of paraphrasing loosely.
- Cite the passages you used like [1] or [2][3].
- Be concise."""


# =====================================================================
# 1. Reading files into sections
#    Every reader returns a list of (section_name, text).
# =====================================================================
# Purpose: read any supported file and split it into (section_name, text) pairs,
#          choosing the right reader by file type. Plain .txt files become one section.
# Example:
#   input:  read_sections(Path("docs/faq.md"))
#   output: [("Patient FAQ", "Clinic: Greenfield Family Clinic (fictional sample)"),
#            ("Do I need an appointment?", "Yes. The clinic works by appointment only, ..."), ...]
def read_sections(path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".md":
        return read_markdown(path)
    return [("", path.read_text(encoding="utf-8", errors="ignore"))]


# Purpose: add a finished section to the list, skipping it if it has no text.
#          Shared by the Markdown and PDF readers.
# Example:
#   input:  sections = []
#           add_section(sections, "Parking", ["Free parking", "for 2 hours."])
#           add_section(sections, "Empty", ["", "  "])          # blank, so skipped
#   output: nothing is returned; sections is now [("Parking", "Free parking\nfor 2 hours.")]
def add_section(sections, name, lines):
    text = "\n".join(lines).strip()
    if text:
        sections.append((name, text))


# Purpose: split a Markdown file into sections. A new section starts at every
#          '#', '##', '###' or '####' heading; text before the first heading is "Intro".
# Example:
#   input:  read_markdown(Path("docs/fees-and-payments.md"))
#   output: [("Fees and Payments Policy", "Clinic: Greenfield Family Clinic ..."),
#            ("Consultation fees", "- Standard consultation (20 minutes): 800 rupees ..."), ...]
def read_markdown(path):
    sections, heading, lines = [], "Intro", []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if re.match(r"#{1,4}\s", line):
            add_section(sections, heading, lines)
            heading, lines = line.lstrip("# ").strip(), []
        else:
            lines.append(line)
    add_section(sections, heading, lines)
    return sections


# Patterns used to clean up and split PDF text
PAGE_NUMBER = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.I)       # "14", "Page 14 of 50"
DOT_LEADER = re.compile(r"(\.\s*){4,}\d*$")                                 # ". . . . . 14" (contents page)
CHAPTER_HEADING = re.compile(r"^(CHAPTER|APPENDIX|PART|SECTION)\s+[A-Z0-9]{1,3}$", re.I)  # "CHAPTER 4"
NUMBERED_HEADING = re.compile(r"^\d{1,2}(\.\d{1,2}){1,2}\s+[A-Z][^.]{1,70}$")             # "4.4 Tip pooling"


# Purpose: split a PDF into sections using its headings, so each chunk can be cited by
#          chapter and section (for example "4.4 Tip pooling (p. 14)") instead of just a page.
# Example:
#   input:  read_pdf(Path("restaurant_docs/copper-lantern-policy-manual.pdf"))
#   output: [..., ("Chapter 12: Front-of-House Service Standards > 12.5 Pets (p. 26)",
#                  "Dogs are welcome on the covered terrace only, on a lead, ..."), ...]
def read_pdf(path):
    """Steps:
      - skip contents pages and remove headers, footers and page numbers;
      - "CHAPTER 4" (with its title on the next line) starts a new chapter;
      - "4.4 Tip pooling" starts a new section inside that chapter;
      - text before the first heading is kept as one section per page.
    Section names look like "Chapter 4: Pay, Tips and Service Charge > 4.4 Tip pooling (p. 14)".
    """
    pages = [(page.extract_text() or "").splitlines() for page in PdfReader(str(path)).pages]
    header_footer = lines_on_most_pages(pages)

    sections, lines = [], []
    chapter, heading, start_page = "", None, 1

    # Purpose: store the section collected so far under its heading and start page.
    # Example:
    #   input:  (no arguments) heading = "Chapter 12: ... > 12.5 Pets", start_page = 26,
    #           lines = ["Dogs are welcome on the covered terrace only, ..."]
    #   output: nothing is returned; adds ("Chapter 12: ... > 12.5 Pets (p. 26)", "Dogs are ...")
    #           to sections. Before the first heading the name is just "page 7".
    def save():
        name = f"{heading} (p. {start_page})" if heading else f"page {start_page}"
        add_section(sections, name, lines)

    for page_no, page_lines in enumerate(pages, 1):
        if is_contents_page(page_lines):
            continue
        if heading is None:  # no heading yet, so every page is its own section
            save()
            lines, start_page = [], page_no

        clean = [l.strip() for l in page_lines if not is_noise(l.strip(), header_footer)]
        clean_iter = iter(clean)
        for line in clean_iter:
            if CHAPTER_HEADING.match(line):
                save()
                title = next(clean_iter, "")  # the chapter title is on the next line
                chapter = f"{line.title()}: {title}" if title else line.title()
                heading, lines, start_page = chapter, [], page_no
            elif NUMBERED_HEADING.match(line):
                save()
                heading = f"{chapter} > {line}" if chapter else line
                lines, start_page = [], page_no
            else:
                lines.append(line)
    save()
    return sections


# Purpose: find the running header and footer lines (text repeated on at least half the
#          pages) so they can be removed; otherwise every chunk would start with the same noise.
# Example:
#   input:  lines_on_most_pages([["HEADER", "a"], ["HEADER", "b"], ["HEADER", "c"], ["HEADER", "d"]])
#   output: {"HEADER"}
#   (a PDF with fewer than 4 pages returns set(), because repetition can't be judged)
def lines_on_most_pages(pages):
    if len(pages) < 4:
        return set()
    counts = Counter(line.strip() for page in pages for line in set(page) if line.strip())
    return {line for line, n in counts.items() if n >= len(pages) / 2}


# Purpose: detect a table-of-contents page (5 or more ". . . . 14" lines) so it is skipped.
#          Its entries look like headings but contain no actual policy text.
# Example:
#   input:  is_contents_page(["1.1 Purpose of this manual . . . . . 8", ...5 such lines...])
#   output: True
#   input:  is_contents_page(["Some ordinary text"])
#   output: False
def is_contents_page(page_lines):
    return sum(bool(DOT_LEADER.search(l.strip())) for l in page_lines) >= 5


# Purpose: decide whether a PDF line should be thrown away: blank lines, headers/footers,
#          page numbers and dot-leader lines.
# Example:
#   input:  is_noise("Page 14 of 50", {"HEADER"})      output: True   (page number)
#   input:  is_noise("HEADER", {"HEADER"})             output: True   (running header)
#   input:  is_noise("", {"HEADER"})                   output: True   (blank line)
#   input:  is_noise("Dogs are welcome.", {"HEADER"})  output: False  (real content, kept)
def is_noise(line, header_footer):
    return (not line or line in header_footer
            or PAGE_NUMBER.match(line) or DOT_LEADER.search(line))


# =====================================================================
# 2. Splitting sections into chunks
# =====================================================================
SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+(?=[A-Z0-9\"'(•-])")
NOT_A_LIST_ITEM = re.compile(r"\n(?!\s*(•|-|\*|\d+\.)\s)")


# Purpose: break text into small pieces (sentences, with bullet points kept separate) that
#          chunk_text() can pack together. Works the same for Markdown and PDF text.
# Example:
#   input:  split_into_sentences("Dogs are welcome on the terrace. Water bowls are\n"
#                                "available.\n• Keep dogs on a lead.")
#   output: ["Dogs are welcome on the terrace.",
#            "Water bowls are available.",          # the line break inside the sentence is joined
#            "• Keep dogs on a lead."]              # the bullet stays separate
def split_into_sentences(text):
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text):
        # PDFs break lines in the middle of sentences; join them back, except before list items.
        paragraph = NOT_A_LIST_ITEM.sub(" ", paragraph.strip())
        for line in paragraph.split("\n"):
            sentences += [s.strip() for s in SENTENCE_END.split(line) if s.strip()]
    return sentences


# Purpose: cut a single sentence that is longer than one chunk (for example a long table
#          row) into pieces at word boundaries, so no chunk goes over the size limit.
# Example:
#   input:  cut_long_sentence("one two three four five six", 10)
#   output: ["one two", "three", "four five", "six"]   # every piece is 10 characters or less
#   input:  cut_long_sentence("short", 10)
#   output: ["short"]
def cut_long_sentence(sentence, size):
    pieces = []
    while len(sentence) > size:
        cut = sentence.rfind(" ", 0, size)
        if cut <= 0:
            cut = size
        pieces.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    if sentence:
        pieces.append(sentence)
    return pieces


# Purpose: pick the last few sentences of a chunk (up to max_chars) to repeat at the start
#          of the next chunk. This overlap keeps a rule findable if it falls on a boundary.
# Example:
#   input:  last_sentences(["First sentence.", "Second one.", "Third one."], 25)
#   output: ["Second one.", "Third one."]   # "Second one. Third one." is 22 characters;
#                                           # adding "First sentence." would go over 25
def last_sentences(sentences, max_chars):
    tail = []
    for sentence in reversed(sentences):
        if len(" ".join([sentence] + tail)) > max_chars:
            break
        tail.insert(0, sentence)
    return tail


# Purpose: turn one section's text into chunks of up to `size` characters (small enough for
#          the embedding model to read fully), each starting with a little overlap.
# Example (with tiny sizes so it is easy to see; the real defaults are 900 and 200):
#   input:  chunk_text("Aaa aaa aaa. Bbb bbb bbb. Ccc ccc ccc. Ddd ddd ddd.", size=30, overlap=13)
#   output: ["Aaa aaa aaa. Bbb bbb bbb.",
#            "Bbb bbb bbb. Ccc ccc ccc.",     # starts with the last sentence of the chunk before
#            "Ccc ccc ccc. Ddd ddd ddd."]
def chunk_text(text, size=CHUNK_CHARS, overlap=OVERLAP_CHARS):
    pieces = [p for s in split_into_sentences(text) for p in cut_long_sentence(s, size)]

    chunks, current = [], []
    for piece in pieces:
        if current and len(" ".join(current + [piece])) > size:
            chunks.append(" ".join(current))
            current = last_sentences(current, overlap)
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


# =====================================================================
# 3. Indexing
# =====================================================================
# Purpose: open the ChromaDB collection stored in DB_DIR (creating it if needed).
#          With reset=True it deletes everything first, for a full rebuild.
# Example:
#   input:  col = get_collection()
#   output: the ChromaDB collection named "policies"; col.count() -> 37 (number of chunks stored)
#   input:  get_collection(reset=True)
#   output: the same collection, now empty (col.count() -> 0)
def get_collection(reset=False):
    client = chromadb.PersistentClient(path=DB_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass  # nothing to delete yet
    return client.get_or_create_collection(COLLECTION)


SUPPORTED = {".md", ".txt", ".pdf"}


# ---------- content fingerprints (duplicate detection) ----------
# Purpose: compute a fingerprint of a file's content. Identical bytes always give the same
#          SHA-256, whatever the file is called, so it detects the same document under a new name.
# Example:
#   input:  content_hash(b"# Parking\nFree for 2 hours.")
#   output: "3f1a9c...e2"   (64 hex characters; any change to the bytes gives a different value)
def content_hash(data):
    return hashlib.sha256(data).hexdigest()


# Purpose: find which file (if any) is already indexed with this content fingerprint.
# Example:
#   input:  file_with_hash("3f1a9c...e2")      output: "faq.md"   (already indexed under that name)
#   input:  file_with_hash("0000...00")        output: None       (content not indexed yet)
def file_with_hash(sha256, col=None):
    col = col or get_collection()
    found = col.get(where={"sha256": sha256}, limit=1, include=["metadatas"])["metadatas"]
    return found[0]["source"] if found else None


# Purpose: get the fingerprint stored for a file name, to tell "unchanged" from "new version".
# Example:
#   input:  hash_of_file("faq.md")       output: "3f1a9c...e2"
#   input:  hash_of_file("missing.md")   output: None   (not indexed, or indexed before hashes existed)
def hash_of_file(name, col=None):
    col = col or get_collection()
    found = col.get(where={"source": name}, limit=1, include=["metadatas"])["metadatas"]
    return found[0].get("sha256") if found else None


# Purpose: count how many chunks a file has in the index.
# Example:
#   input:  chunk_count("faq.md")      output: 8
#   input:  chunk_count("missing.md")  output: 0
def chunk_count(name, col=None):
    col = col or get_collection()
    return len(col.get(where={"source": name}, include=[])["ids"])


# Purpose: add one file to the index (read -> chunk -> store), replacing any chunks it had
#          before. Each chunk also stores the file's content fingerprint (sha256), which the
#          duplicate checks use. Used by ingest() and by the API upload. Returns the chunk count.
# Example:
#   input:  index_file(Path("docs/faq.md"))
#   output: 8    # faq.md was split into 8 chunks and stored; calling it again still leaves 8, not 16
#   Each stored chunk looks like:
#     id:       "faq.md-5"
#     text:     "Is parking available?\nFree parking is available behind the building ..."
#     metadata: {"source": "faq.md", "section": "Is parking available?", "sha256": "3f1a9c...e2"}
def index_file(path, col=None):
    col = col or get_collection()
    sha256 = content_hash(path.read_bytes())

    # Read and chunk first: if the file can't be read (e.g. a damaged PDF), this raises an
    # error before anything is deleted, so the previous version stays in the index.
    ids, docs, metas = [], [], []
    for section, text in read_sections(path):
        for chunk in chunk_text(text):
            ids.append(f"{path.name}-{len(ids)}")
            # Put the heading in front so the embedding knows what the chunk is about.
            docs.append(f"{section}\n{chunk}" if section else chunk)
            metas.append({"source": path.name, "section": section, "sha256": sha256})

    col.delete(where={"source": path.name})  # remove the old version, so nothing is duplicated
    if docs:
        col.add(ids=ids, documents=docs, metadatas=metas)
    return len(docs)


# Purpose: rebuild the whole index from every supported file in DOCS_DIR
#          (what "python rag.py ingest" runs). A file whose content is identical to one
#          already indexed in this run is skipped, so copies in the folder aren't indexed twice.
# Example:
#   input:  ingest()          (no arguments; uses DOCS_DIR and DB_DIR)
#   output: nothing is returned; prints "Indexed 37 chunks from 6 files."
#           With a copy in the folder it also prints
#           "Skipped faq-copy.md: same content as faq.md"
#           If the folder has no supported files it stops with "No documents found. ..."
def ingest():
    files = sorted(p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in SUPPORTED)
    col = get_collection(reset=True)
    seen, total, indexed = {}, 0, 0  # seen: content fingerprint -> first file name with it
    for path in files:
        sha256 = content_hash(path.read_bytes())
        if sha256 in seen:
            print(f"Skipped {path.name}: same content as {seen[sha256]}")
            continue
        seen[sha256] = path.name
        total += index_file(path, col)
        indexed += 1
    if not total:
        sys.exit(f"No documents found. Put .md, .txt or .pdf files in ./{DOCS_DIR}")
    print(f"Indexed {total} chunks from {indexed} files.")


# =====================================================================
# 4. Retrieval and answering
# =====================================================================
# Purpose: find the k chunks whose meaning is closest to the question.
#          Returns a list of (chunk_text, {"source": ..., "section": ...}).
# Example:
#   input:  retrieve("Is parking free?", k=1)
#   output: [("Is parking available?\nFree parking is available behind the building ...",
#             {"source": "faq.md", "section": "Is parking available?"})]
def retrieve(question, k=TOP_K):
    res = get_collection().query(query_texts=[question], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))


# Purpose: answer a question by sending the retrieved chunks to the LLM (Groq) with rules
#          to use only that text. Pass `hits` to reuse chunks you already retrieved.
#          Returns (answer_text, list_of_sources).
# Example:
#   input:  ask("Is parking free?")
#   output: ("Yes, parking is free for patients (up to 2 hours) behind the building. [1]",
#            [{"source": "faq.md", "section": "Is parking available?"}, ...4 more sources...])
#   (the exact wording comes from the LLM, so it can differ slightly each time)
def ask(question, hits=None):
    if hits is None:
        hits = retrieve(question)
    context = "\n\n".join(
        f"[{i}] ({m['source']}, {m['section']})\n{text}" for i, (text, m) in enumerate(hits, 1)
    )
    client = Groq()  # reads GROQ_API_KEY from the environment
    resp = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=1500,
        reasoning_effort="low",  # gpt-oss is a reasoning model; "low" keeps answers fast
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content, [m for _, m in hits]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "ingest":
        ingest()
    elif len(sys.argv) >= 3 and sys.argv[1] == "ask":
        answer, sources = ask(" ".join(sys.argv[2:]))
        print(answer)
        print("\nSources retrieved:")
        for i, m in enumerate(sources, 1):
            print(f"  [{i}] {m['source']} - {m['section']}")
    else:
        print(__doc__)
