"""CO-2 Session 4: Chunking strategies"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
from lab_functions import recursive_split, sentences_of

def as_chunks(doc, texts):
    return [{"doc": doc["id"], "text": t} for t in texts]

methods = {
    "fixed": fixed_chunks,
    "recursive": lambda d: as_chunks(d, recursive_split(d["text"])),
    "sentence window": lambda d: as_chunks(d, [" ".join(s[i:i + 5]) for s in [sentences_of(d["text"])] for i in range(0, len(s), 4)]),
}
rows = []
for name, method in methods.items():
    index = Index(chunk_all(docs, method))
    rows.append(evaluate(name, index, index.hybrid, questions, question_set))
save("co2_s4_chunking", "Session 4: Chunking", rows)
