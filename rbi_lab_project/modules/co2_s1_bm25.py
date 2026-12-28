"""CO-2 Session 1: BM25 and BM25+"""
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs), dense=False)
rows = [evaluate("bm25", index, index.bm25, questions, question_set)]
index.bm25_model = BM25([tokenize(c["text"]) for c in index.chunks], variant="plus")
rows.append(evaluate("bm25+", index, index.bm25, questions, question_set))
save("co2_s1_bm25", "Session 1: BM25", rows)
