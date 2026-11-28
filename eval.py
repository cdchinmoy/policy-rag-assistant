"""Score the RAG pipeline against a list of test questions.

Each question in the JSON file looks like this:
  {"question": "Can I bring my dog to dinner?",
   "expected_source": "copper-lantern-policy-manual.pdf",   # file that holds the answer (null if none)
   "expected_section": "12.5 Pets",                          # optional: part of the section name
   "expected_answer": "Only on the terrace, on a lead"}

A question passes retrieval if one of the retrieved chunks comes from expected_source
and, when expected_section is given, its section name contains that text.
(For a single big PDF, every chunk has the same file name, so the section check matters.)

-------------------------------------------------------------------------------------------
FLOW:  python eval.py [options]  -  questions file  ->  scores printed to the screen
-------------------------------------------------------------------------------------------

  main()
   |
   |-- parse_args() ...................... command line -> Namespace(questions=..., docs=...)
   |
   |-- choose_folders(args) .............. sets rag.DOCS_DIR and rag.DB_DIR
   |                                       e.g. restaurant_docs -> chroma_db_restaurant_docs
   |
   |-- rag.ingest() ...................... only if --ingest, or the index folder is missing
   |
   |-- load the questions file ........... [{"question": ..., "expected_source": ...}, ...]
   |
   |-- for each question:
   |    |
   |    |-- rag.retrieve(question) ....... 5 chunks: [(text, {"source", "section"}), ...]
   |    |
   |    |-- expected_source given?
   |    |     yes -> find_rank(case, hits) ... 1..5 = RETRIEVED (rank n), None = MISSED
   |    |     no  -> "(no source expected)"    the answer should say "I don't know"
   |    |
   |    |-- rag.ask(question, hits) ....... skipped with --retrieval-only
   |    |                                   reuses the same 5 chunks, returns the LLM answer
   |    |
   |    '-- print question, retrieval result, expected answer, LLM answer
   |
   '-- print "Retrieval hit rate: 14/14 = 100%   (ranked first: 14/14)"

  Data for one question (example):
    case     {"question": "Is parking free?", "expected_source": "faq.md", ...}
    hits     [("Is parking available?\\nFree parking ...", {"source": "faq.md", ...}), ...]
    rank     1
    printed  Retrieval: RETRIEVED (rank 1)
-------------------------------------------------------------------------------------------

Usage:
  python eval.py                                     # clinic: questions.json + docs/
  python eval.py --questions restaurant_questions.json --docs restaurant_docs
  python eval.py --retrieval-only                    # skip the LLM (no API key needed)
  python eval.py --ingest                            # rebuild the index first
"""
import argparse
import json
import pathlib

import rag


# Purpose: read the command-line options (--questions, --docs, --db, --ingest, --retrieval-only).
# Example:
#   input:  python eval.py --docs restaurant_docs --retrieval-only     (from the command line)
#   output: Namespace(questions="questions.json", docs="restaurant_docs", db=None,
#                     ingest=False, retrieval_only=True)
def parse_args():
    parser = argparse.ArgumentParser(description="Score the RAG pipeline.")
    parser.add_argument("--questions", default="questions.json", help="questions file")
    parser.add_argument("--docs", help="documents folder (default: docs)")
    parser.add_argument("--db", help="index folder (default: chroma_db, or chroma_db_<docs folder>)")
    parser.add_argument("--ingest", action="store_true", help="rebuild the index first")
    parser.add_argument("--retrieval-only", action="store_true", help="only check retrieval, skip the LLM")
    return parser.parse_args()


# Purpose: point rag.py at the right documents folder and index folder. Each document set
#          gets its own index, so evaluating the restaurant PDF never overwrites the clinic index.
# Example:
#   input:  choose_folders(Namespace(docs="restaurant_docs", db=None, ...))
#   output: nothing is returned; sets rag.DOCS_DIR = "restaurant_docs"
#           and rag.DB_DIR = "chroma_db_restaurant_docs"
#   input:  choose_folders(Namespace(docs=None, db=None, ...))
#   output: nothing changes; rag.py keeps "docs" and "chroma_db"
def choose_folders(args):
    if args.docs:
        rag.DOCS_DIR = pathlib.Path(args.docs)
        if args.docs != "docs":
            rag.DB_DIR = f"chroma_db_{rag.DOCS_DIR.name}"
    if args.db:
        rag.DB_DIR = args.db


# Purpose: decide whether retrieval found the right place for one question. Returns the
#          rank (1 = best) of the first chunk from the expected file (and section, if given),
#          or None if none of the retrieved chunks match.
# Example:
#   hits = [("...", {"source": "faq.md", "section": "Is parking available?"}),
#           ("...", {"source": "fees-and-payments.md", "section": "Refunds"})]
#   input:  find_rank({"expected_source": "fees-and-payments.md"}, hits)
#   output: 2      # the matching file is the 2nd chunk
#   input:  find_rank({"expected_source": "fees-and-payments.md", "expected_section": "Insurance"}, hits)
#   output: None   # right file, but no retrieved chunk is from the "Insurance" section
def find_rank(case, hits):
    for rank, (_, meta) in enumerate(hits, 1):
        right_file = meta["source"] == case["expected_source"]
        section = case.get("expected_section")
        right_section = not section or section.lower() in meta["section"].lower()
        if right_file and right_section:
            return rank
    return None


# Purpose: run the evaluation: build the index if needed, check retrieval for every question,
#          optionally get the LLM's answer, and print the hit rate at the end.
# Example:
#   input:  python eval.py --retrieval-only
#   output: nothing is returned; prints for each question:
#             --- 13. Is parking free?
#             Retrieval: RETRIEVED (rank 1)
#             Expected:  Yes, free for up to 2 hours behind the building
#           and finally:
#             Retrieval hit rate: 14/14 = 100%   (ranked first: 14/14)
def main():
    args = parse_args()
    choose_folders(args)
    print(f"Docs: {rag.DOCS_DIR}   Index: {rag.DB_DIR}   Questions: {args.questions}")

    if args.ingest or not pathlib.Path(rag.DB_DIR).exists():
        rag.ingest()

    with open(args.questions, encoding="utf-8") as f:
        cases = json.load(f)

    answerable = found = ranked_first = 0

    for n, case in enumerate(cases, 1):
        question = case["question"]
        hits = rag.retrieve(question)  # the same chunks are checked here and sent to the LLM

        if case["expected_source"]:
            answerable += 1
            rank = find_rank(case, hits)
            if rank:
                found += 1
                ranked_first += rank == 1
                status = f"RETRIEVED (rank {rank})"
            else:
                status = "MISSED"
        else:
            status = "(no source expected)"

        print(f"\n--- {n}. {question}")
        print(f"Retrieval: {status}")
        if case.get("expected_section"):
            print(f"Section:   expected '{case['expected_section']}', top hit '{hits[0][1]['section']}'")
        print(f"Expected:  {case['expected_answer']}")
        if not args.retrieval_only:
            answer, _ = rag.ask(question, hits=hits)
            print(f"Answer:    {answer}")

    if answerable:
        print(f"\nRetrieval hit rate: {found}/{answerable} = {found / answerable:.0%}"
              f"   (ranked first: {ranked_first}/{answerable})")
    if not args.retrieval_only:
        print("Now read each answer and mark it correct / wrong / ungrounded by hand.")


if __name__ == "__main__":
    main()
