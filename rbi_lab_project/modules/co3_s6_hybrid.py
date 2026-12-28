"""CO-3 Session 6: vector search compared with vector search plus graph expansion."""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
edges = [e for e in json.loads((ROOT / "results" / "graph.json").read_text(encoding="utf-8"))
         if e["relation"] != "APPLIES_TO"]

def graph_search(question):
    hits = index.hybrid(question)
    seeds = {index.chunks[i]["doc"] for i in hits[:5]}
    targets = {e["target"] for e in edges if e["source"] in seeds}
    linked = {e["source"] for e in edges if e["target"] in targets} - seeds
    extra = [i for i in hits[5:] if index.chunks[i]["doc"] in linked]
    return hits[:5] + extra + [i for i in hits[5:] if i not in extra]

rows = [evaluate("hybrid only", index, index.hybrid, questions, question_set),
        evaluate("hybrid + graph", index, graph_search, questions, question_set)]
save("co3_s6_hybrid", "CO-3 Session 6: Graph + vector", rows)
