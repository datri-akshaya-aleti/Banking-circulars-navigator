"""CO-2 Session 3: Reciprocal rank fusion"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
rows = [evaluate("hybrid (RRF)", index, index.hybrid, questions, question_set)]
save("co2_s3_fusion", "Session 3: Hybrid fusion", rows)
