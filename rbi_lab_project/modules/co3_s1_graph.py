"""CO-3 Session 1: build a first knowledge graph from the RBI files."""
import re
from common import *

REFERENCE = re.compile(r"\b(?:RBI/\d{4}-\d{2,4}/\d+|D[A-Za-z]{1,6}\.[A-Za-z0-9.()/ -]{4,50}?/\d{4}-\d{2})")

docs = load_docs()
edges = []
for doc in docs:
    text = " ".join(doc["text"].split())
    entity = re.search(r"\(([^)]*(?:Banks?|Companies|Institutions)[^)]*)\)", doc["title"].replace("-", " "))
    if entity:
        edges.append({"source": doc["id"], "relation": "APPLIES_TO", "target": entity.group(1), "evidence": doc["title"]})
    for match in REFERENCE.finditer(text):
        nearby = text[max(0, match.start() - 150): match.end() + 100]
        if re.search("supersed|repeal|withdrawn", nearby, re.I):
            relation = "SUPERSEDES"
        elif re.search("amend", nearby, re.I):
            relation = "AMENDS"
        else:
            relation = "MENTIONS"
        edges.append({"source": doc["id"], "relation": relation, "target": match.group(), "evidence": nearby})

(ROOT / "results" / "graph.json").write_text(json.dumps(edges), encoding="utf-8")
counts = {r: sum(e["relation"] == r for e in edges) for r in {e["relation"] for e in edges}}
save("co3_s1_graph", "CO-3 Session 1: Graph", [], [{"question": "Candidate links found", "output": str(counts)}])
print(counts)
