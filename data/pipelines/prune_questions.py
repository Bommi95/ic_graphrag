"""
Removes test questions whose evidence quote no longer appears in the corpus,
e.g. after a parser change (citation markers dropped, captions separated).

A quote is looked up in its paper's cleaned paragraphs, the same text the
chunking strategies use (chunk_experiments.load_docs), so a question is kept
only if a chunk can actually contain its evidence.

Before writing, the current file is backed up next to it as
questions.backup-<timestamp>.jsonl. Afterwards, rerun gen_questions.py: it
resumes and fills the freed places in each section quota.

Usage:
    python prune_questions.py              # report only, changes nothing
    python prune_questions.py --apply      # back up, then remove the broken questions
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from chunk_experiments import load_docs


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Remove questions whose evidence is gone")
    parser.add_argument("--questions", default=str(here.parents[1] / "eval/questions.jsonl"))
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--apply", action="store_true", help="actually rewrite the file")
    args = parser.parse_args()

    # Each paper's chunkable text, keyed like the questions' paper_id
    paper_text = {doc["id"]: normalize(" ".join(t for _, t in units))
                  for doc, units in load_docs(Path(args.output_dir))}

    questions_path = Path(args.questions)
    questions = [json.loads(line) for line in open(questions_path)]
    kept, removed = [], []
    for q in questions:
        text = paper_text.get(q["paper_id"])
        if text is None:
            removed.append((q, "paper no longer chunked (retracted or not English)"))
        elif normalize(q["evidence_quote"]) not in text:
            removed.append((q, "evidence quote not found in the cleaned text"))
        else:
            kept.append(q)

    print(f"{len(questions)} questions: {len(kept)} still valid, {len(removed)} broken")
    for q, reason in removed:
        print(f"  - [{q['section_type']}] {reason}\n      {q['question'][:110]}")

    if not args.apply:
        print("\nReport only. Rerun with --apply to back up and remove them.")
    elif removed:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = questions_path.with_name(f"{questions_path.stem}.backup-{stamp}.jsonl")
        shutil.copy(questions_path, backup)
        with open(questions_path, "w") as f:
            for q in kept:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"\nBacked up to {backup.name}; removed {len(removed)} questions.")
        print("Now rerun gen_questions.py with the same --model to fill the gaps.")
