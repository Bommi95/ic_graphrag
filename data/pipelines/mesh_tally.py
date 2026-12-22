"""
Tallies MeSH headings and author keywords across a batch job's raw/*.json,
to show the corpus's real concept distribution before designing an ontology
(no LLM cost).

Writes <output_dir>/mesh_tally.json and prints the top terms.

Usage:
    python mesh_tally.py output/interstitial_cystitis [top_n]
"""

import json
import sys
from collections import Counter
from pathlib import Path


def tally(output_dir: str) -> dict:
    descriptors, major, qualifiers, qualified, keywords = (Counter() for _ in range(5))
    total = with_mesh = with_kw = 0

    for raw_file in sorted((Path(output_dir) / "raw").glob("batch_*.json")):
        with open(raw_file) as f:
            articles = json.load(f)
        for article in articles:
            total += 1
            mesh = article.get("mesh_headings") or []
            kws = article.get("keywords") or []
            with_mesh += bool(mesh)
            with_kw += bool(kws)

            # Count each term once per article (document frequency)
            descriptors.update({m["descriptor"] for m in mesh if m.get("descriptor")})
            major.update({m["descriptor"] for m in mesh if m.get("descriptor") and m.get("major_topic")})
            qualifiers.update({q for m in mesh for q in m.get("qualifiers", [])})
            qualified.update({
                f"{m['descriptor']} / {q}"
                for m in mesh if m.get("descriptor") for q in m.get("qualifiers", [])
            })
            # Keywords are free text, so normalize case before counting
            keywords.update({k.strip().lower() for k in kws if k and k.strip()})

    return {
        "articles": total,
        "articles_with_mesh": with_mesh,
        "articles_with_keywords": with_kw,
        "mesh_descriptors": descriptors.most_common(),
        "mesh_major_topics": major.most_common(),
        "mesh_qualifiers": qualifiers.most_common(),
        "mesh_descriptor_qualifiers": qualified.most_common(),
        "keywords": keywords.most_common(),
    }


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "output/interstitial_cystitis"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    result = tally(output_dir)
    out_path = Path(output_dir) / "mesh_tally.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Articles: {result['articles']}  "
          f"with MeSH: {result['articles_with_mesh']}  "
          f"with keywords: {result['articles_with_keywords']}")
    for name in ("mesh_major_topics", "mesh_qualifiers", "mesh_descriptor_qualifiers", "keywords"):
        print(f"\nTop {top_n} {name} ({len(result[name])} distinct):")
        for term, n in result[name][:top_n]:
            print(f"  {n:6d}  {term}")
    print(f"\nFull tally -> {out_path}")
