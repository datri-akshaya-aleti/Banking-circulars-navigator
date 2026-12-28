"""CO-3 Session 2: ask the model for triples, keeping only the allowed relations."""
import csv, re
from common import *

ALLOWED = {"SUPERSEDES", "AMENDS", "APPLIES_TO"}

def parse_triples(reply):
    match = re.search(r"\[.*\]", reply, flags=re.S)
    if not match:
        return []
    raw = re.sub(r",\s*([\]}])", r"\1", match.group(0))   # trailing commas (from the lab)
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [t for t in items if isinstance(t, dict) and t.get("relation") in ALLOWED
            and t.get("subject") and t.get("object")]

triples = []
for doc in load_docs()[:10]:
    prompt = ("Extract facts from this RBI text as a JSON list of objects with keys subject, relation, object. "
              f"Allowed relations: {sorted(ALLOWED)}. Use only what the text says.\n\n{doc['text'][:5000]}")
    for t in parse_triples(llm(prompt)):
        triples.append({"doc": doc["id"], "subject": t["subject"], "relation": t["relation"], "object": t["object"], "correct": ""})

with open(ROOT / "results" / "triples_to_check.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, ["doc", "subject", "relation", "object", "correct"])
    writer.writeheader()
    writer.writerows(triples)
save("co3_s2_extraction", "CO-3 Session 2: Extraction", [],
     [{"question": f"{len(triples)} triples extracted", "output": json.dumps(triples[:10], indent=2)}])
