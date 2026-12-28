"""CO-1: Naive RAG baseline"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
rows = [evaluate("naive (dense)", index, index.dense, questions, question_set)]
samples = [{"question": q["question"], "output": answer(index, index.dense, q["question"])[0]} for q in questions[:5]]
save("co1_naive_rag", "CO-1 Naive RAG", rows, samples)
