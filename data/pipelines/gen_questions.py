"""
Generates the retrieval test set: questions an LLM writes from randomly
sampled paragraphs, each with the exact sentence(s) that answer it.

A retrieved chunk counts as a hit if it contains the evidence quote, which
works the same for every chunking strategy (chunk IDs would not).

Questions must be specific to their paragraph: a generic question ("what are
the symptoms of IC/BPS?") is answered by many passages, so retrieving any of
the others would be scored as a miss and blur the comparison.

Sampling:
  - paragraphs come from chunk_experiments.load_docs(), i.e. the same cleaned
    text every strategy chunks (no noise sections, no retracted papers)
  - spread across section types by QUOTAS, at most one question per paper
  - only substantive paragraphs (MIN_WORDS..MAX_WORDS)

A paragraph is skipped, and the next one in its pool tried, when the model
marks it unsuitable (general background only) or its evidence quote does not
appear word-for-word in the paragraph. Skipped paragraphs are logged to
questions_rejected.jsonl.

Resumable: kept and skipped paragraphs are not tried again on rerun.

Usage:
    python gen_questions.py --list-models            # see which models your key can use
    python gen_questions.py --model <model-name>     # generate (default 100 questions)
"""

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path

from openai import OpenAI

from check_neo4j import load_env
from chunk_experiments import load_docs

# How many questions per section type (sums to 100)
QUOTAS = {"results": 35, "discussion": 25, "methods": 20, "introduction": 15, "other": 5}
SECTION_TYPES = {
    "results": re.compile(r"result|finding|outcome", re.I),
    "discussion": re.compile(r"discussion|conclusion|summary", re.I),
    "methods": re.compile(r"method|material|patient|participant|design|procedure|statistic", re.I),
    "introduction": re.compile(r"introduction|background", re.I),
}
MIN_WORDS, MAX_WORDS = 60, 400

PROMPT = """You are building a test set to evaluate how well a search engine retrieves \
the exact passage that answers a question. The search engine covers ~1,000 research \
papers on interstitial cystitis / bladder pain syndrome (IC/BPS), so many papers share \
the same background knowledge.

Below is one paragraph from one paper. Write ONE question that THIS paragraph answers \
and that almost no other paragraph in the collection would answer.

The question must:
- Target a specific fact in this paragraph: a finding, number, dose, duration, \
comparison, measurement, method detail, or named mechanism. It is about the content \
of the paragraph, not about the paper itself (not "what did this paper study?").
- Include enough context to single out this study: the population, intervention, \
model, or design (e.g. "in a rat cyclophosphamide model", "in women treated with \
intravesical DMSO"), but do not mention the paper's title, authors or year.
- Be self-contained: no "this study", "the authors", "the patients".
- Be phrased as a researcher or clinician would type it. Keep technical terms (drug, \
gene, protein, questionnaire names) as they are; otherwise do not copy whole phrases.
- Not be a yes/no question.

Bad (generic, many papers answer it): "What are the symptoms of IC/BPS?"
Good (specific): "How much did the O'Leary-Sant symptom score drop after 6 weeks of \
intravesical hyaluronic acid in women with IC/BPS?"

If the paragraph only restates general background knowledge, or has no specific fact \
worth asking about, set suitable to false and leave the other fields empty.

Return:
- suitable: true or false
- question: the question
- answer: a short answer (one sentence at most)
- evidence_quote: the shortest sentence or run of consecutive sentences from the \
paragraph that contains the answer, copied EXACTLY, character for character

Paper title: {title}
Section: {section}
Paragraph:
{paragraph}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "suitable": {"type": "boolean"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence_quote": {"type": "string"},
    },
    "required": ["suitable", "question", "answer", "evidence_quote"],
    "additionalProperties": False,
}


def normalize(text: str) -> str:
    """Whitespace-insensitive comparison form."""
    return " ".join(text.split()).lower()


def section_type(path: list) -> str:
    for name, pattern in SECTION_TYPES.items():
        if pattern.search(path[0]):
            return name
    return "other"


def candidate_pools(docs: list, seed: int = 7) -> dict:
    """Every eligible paragraph, grouped by section type, in a fixed random
    order. The main loop walks each pool until its quota is filled, so an
    unsuitable paragraph is simply replaced by the next one."""
    pools = {t: [] for t in QUOTAS}
    for doc, units in docs:
        for path, paragraph in units:
            if MIN_WORDS <= len(paragraph.split()) <= MAX_WORDS:
                stype = section_type(path)
                pools[stype].append({
                    "paragraph_id": hashlib.sha1(paragraph.encode()).hexdigest()[:12],
                    "paper_id": doc["id"], "title": doc["title"],
                    "section": " > ".join(path), "section_type": stype, "paragraph": paragraph,
                })
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def generate(client, model: str, item: dict) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(**item)}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "test_question", "schema": SCHEMA, "strict": True}},
    )
    return json.loads(response.choices[0].message.content)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate retrieval test questions")
    parser.add_argument("--model", help="OpenAI model name (see --list-models)")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--out", default=str(here.parents[1] / "eval/questions.jsonl"))
    args = parser.parse_args()

    load_env(here.parents[1] / ".env")  # project-root .env
    client = OpenAI(api_key=os.environ["OPEN_AI_API_KEY"])

    if args.list_models:
        for m in sorted(m.id for m in client.models.list()):
            print(m)
        raise SystemExit
    if not args.model:
        parser.error("--model is required (run --list-models to see options)")

    out = Path(args.out)
    rejected_log = out.with_name(out.stem + "_rejected.jsonl")
    out.parent.mkdir(exist_ok=True)

    # Resume: skip paragraphs already kept or rejected in earlier runs
    kept_items = read_jsonl(out)
    tried = {q["paragraph_id"] for q in kept_items} | {r["paragraph_id"] for r in read_jsonl(rejected_log)}
    used_papers = {q["paper_id"] for q in kept_items}  # at most one question per paper

    pools = candidate_pools(load_docs(Path(args.output_dir)))
    with open(out, "a") as f_out, open(rejected_log, "a") as f_rej:
        for stype, quota in QUOTAS.items():
            have = sum(q["section_type"] == stype for q in kept_items)
            print(f"\n{stype}: {have}/{quota} already")
            for item in pools[stype]:
                if have >= quota:
                    break
                if item["paragraph_id"] in tried or item["paper_id"] in used_papers:
                    continue
                tried.add(item["paragraph_id"])

                result = generate(client, args.model, item)
                if not result["suitable"]:
                    reason = "unsuitable (general background, no specific fact)"
                # The quote must really be in the paragraph, or hits can't be scored
                elif normalize(result["evidence_quote"]) not in normalize(item["paragraph"]):
                    reason = "evidence quote not found in paragraph"
                else:
                    reason = None

                if reason:
                    f_rej.write(json.dumps({"paragraph_id": item["paragraph_id"], "reason": reason}) + "\n")
                    print(f"  skipped: {reason}")
                    continue

                f_out.write(json.dumps({**item, **result, "source": "generated", "model": args.model},
                                       ensure_ascii=False) + "\n")
                used_papers.add(item["paper_id"])
                have += 1
                print(f"  [{have}/{quota}] {result['question'][:110]}")

    print(f"\nQuestions: {out}\nSkipped paragraphs: {rejected_log}")
