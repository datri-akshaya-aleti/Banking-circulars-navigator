"""CO-1: context recall and precision for three chunking methods.
Needs gold questions that also have an "answer" field."""
from common import *
from lab_functions import recursive_split, sentences_of

docs = load_docs()
questions, question_set = load_questions(docs)
questions = [q for q in questions if q.get("answer")][:10]
if not questions:
    print('Skipping: add "answer" to the questions in eval/questions.jsonl')
    raise SystemExit(0)

def wrap(doc, texts):
    return [{"doc": doc["id"], "text": t} for t in texts]

def says_yes(prompt):
    return llm(prompt + "\nReply with only yes or no.").strip().lower().startswith("yes")

methods = {
    "fixed": fixed_chunks,
    "recursive": lambda d: wrap(d, recursive_split(d["text"])),
    "sentence window": lambda d: wrap(d, [" ".join(s[i:i + 5]) for s in [sentences_of(d["text"])] for i in range(0, len(s), 4)]),
}
rows = []
for name, method in methods.items():
    index = Index(chunk_all(docs, method))
    recall, precision = [], []
    for q in questions:
        texts = [index.chunks[i]["text"] for i in index.dense(q["question"])[:5]]
        context = "\n\n".join(texts)
        claims = [c for c in sentences_of(q["answer"]) if c]
        recall.append(np.mean([says_yes(f"Context:\n{context}\n\nIs this claim supported? {c}") for c in claims]))
        precision.append(np.mean([says_yes(f"Question: {q['question']}\nPassage: {t}\nDoes the passage help answer it?") for t in texts]))
    rows.append({"method": name, "context_recall": float(np.mean(recall)),
                 "context_precision": float(np.mean(precision)), "question_set": question_set})
save("co1_context_recall", "CO-1: Context recall", rows)
