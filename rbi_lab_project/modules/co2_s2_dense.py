"""CO-2 Session 2: Dense retrieval"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
rows = [evaluate("dense", index, index.dense, questions, question_set)]
save("co2_s2_dense", "Session 2: Dense", rows)
