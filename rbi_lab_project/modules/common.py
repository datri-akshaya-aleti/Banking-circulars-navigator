"""Shared code: load the RBI PDFs, search them, score the results and save them."""
import json, math, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder
from lab_functions import BM25, tokenize, rrf, fixed_chunks

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(r"C:\Users\aleti\rbi-project\rbi_data\Master-Directions")
LIMIT = 10   # start small; set to None to use every PDF

def load_docs():
    cache = ROOT / "results" / f"docs_{LIMIT}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    files = sorted(DATA_DIR.rglob("*.pdf"))
    if not files:
        raise SystemExit(f"No PDFs found in {DATA_DIR}")
    if LIMIT:
        files = files[::max(1, len(files) // LIMIT)][:LIMIT]
    docs = []
    for pdf in files:
        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        if text.strip():
            docs.append({"id": pdf.name, "title": pdf.stem.split("_", 3)[-1], "text": text})
    cache.write_text(json.dumps(docs), encoding="utf-8")
    return docs

def load_questions(docs):
    path = ROOT / "eval" / "questions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    if questions:
        return questions, "gold"
    # only checks that the code runs; titles make searching far too easy
    return [{"question": d["title"], "doc": d["id"]} for d in docs[:20]], "smoke-test"

def chunk_all(docs, method=fixed_chunks):
    return [chunk for doc in docs for chunk in method(doc)]

@lru_cache(maxsize=None)
def embedder():
    return SentenceTransformer("BAAI/bge-small-en-v1.5")

@lru_cache(maxsize=None)
def reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

class Index:
    def __init__(self, chunks, dense=True):
        self.chunks = chunks
        self.bm25_model = BM25([tokenize(c["text"]) for c in chunks])
        self.vectors = None
        if dense:
            self.vectors = embedder().encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)

    def bm25(self, question):
        return list(np.argsort(-self.bm25_model.get_scores(tokenize(question)))[:50])

    def dense(self, question):
        query = embedder().encode(question, normalize_embeddings=True)
        return list(np.argsort(-(self.vectors @ query))[:50])

    def hybrid(self, question):
        return rrf([self.bm25(question), self.dense(question)])[0][:50]

    def rerank(self, question):
        top = self.hybrid(question)[:30]
        scores = reranker().predict([(question, self.chunks[i]["text"]) for i in top])
        return [top[i] for i in np.argsort(-scores)]

def evaluate(name, index, search, questions, question_set):
    recall, mrr, ndcg, latency = [], [], [], []
    for item in questions:
        start = time.time()
        hits = search(item["question"])
        latency.append((time.time() - start) * 1000)
        ranked = list(dict.fromkeys(index.chunks[i]["doc"] for i in hits))[:10]
        rank = ranked.index(item["doc"]) + 1 if item["doc"] in ranked else 0
        recall.append(1 if 0 < rank <= 5 else 0)
        mrr.append(1 / rank if rank else 0)
        ndcg.append(1 / math.log2(rank + 1) if rank else 0)
    return {"method": name, "recall@5": float(np.mean(recall)), "mrr@10": float(np.mean(mrr)),
            "ndcg@10": float(np.mean(ndcg)), "latency_ms": float(np.mean(latency)),
            "chunks": len(index.chunks), "question_set": question_set}

def answer(index, search, question):
    hits = search(question)[:5]
    context = "\n\n".join(f"[{index.chunks[i]['doc']}]\n{index.chunks[i]['text']}" for i in hits)
    prompt = ("Answer only from the context and cite the file name. If the answer is missing, "
              f"say not found.\n\n{context}\n\nQuestion: {question}")
    try:
        reply = requests.post("http://localhost:11434/api/generate", timeout=300, json={
            "model": "llama3.2:3b", "prompt": prompt, "stream": False,
            "options": {"num_ctx": 8192, "temperature": 0}})
        reply.raise_for_status()
        text = reply.json()["response"]
    except requests.RequestException as error:
        text = f"Ollama is not available: {error}"
    return text, context

def save(name, title, rows, samples=()):
    path = ROOT / "results" / f"{name}.result.json"
    path.write_text(json.dumps({"title": title, "rows": rows, "samples": list(samples)}, indent=2), encoding="utf-8")
    for row in rows:
        print(row)


def llm(prompt):
    reply = requests.post("http://localhost:11434/api/generate", timeout=300, json={
        "model": "llama3.2:3b", "prompt": prompt, "stream": False, "options": {"temperature": 0}})
    reply.raise_for_status()
    return reply.json()["response"]
