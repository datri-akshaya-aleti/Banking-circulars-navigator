"""CO-2 Session 5: Cross-encoder reranking"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
rows = [evaluate("hybrid + reranker", index, index.rerank, questions, question_set)]
samples = [{"question": q["question"], "output": answer(index, index.rerank, q["question"])[0]} for q in questions[:5]]
save("co2_s5_rerank", "Session 5: Reranking", rows, samples)
