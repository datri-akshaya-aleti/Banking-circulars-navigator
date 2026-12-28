"""CO-1 Session 2: no context vs long context vs RAG (fine-tuning is discussed, not run)."""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
by_id = {d["id"]: d["text"] for d in docs}

samples = []
for q in questions[:3]:
    hits = index.dense(q["question"])[:5]
    contexts = {
        "no context": "",
        "long context": by_id[q["doc"]][:24000],   # start of the correct document
        "RAG": "\n\n".join(index.chunks[i]["text"] for i in hits),
    }
    for name, context in contexts.items():
        start = time.time()
        reply = llm(f"{context}\n\nAnswer briefly: {q['question']}")
        samples.append({"question": f"{name}: {q['question']}",
                        "output": f"{reply}\n\nTime {time.time() - start:.1f} s, about {len(context) // 4} context tokens"})
save("co1_session2", "CO-1 Session 2: RAG vs long context", [], samples)
