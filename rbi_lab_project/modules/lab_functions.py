"""Functions copied unchanged from the CO-2 lab notebooks (Sessions 1, 3 and 4)."""
import math, re, unicodedata
from collections import Counter
import numpy as np
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def n_tokens(text):
    return len(TOK(text, add_special_tokens=False)["input_ids"])


def tokenize(text):
    """Lower-case, Unicode-normalise (NFC) and split on spaces / punctuation.
    Works for English, Hindi (incl. the danda '।') and Telugu: we split on separators
    instead of using \\w+, because \\w+ would break Indic words at vowel signs (matras)."""
    text = unicodedata.normalize("NFC", text.lower())
    return re.findall(r"[^\s.,!?;:()\[\]\"'।॥|/\-]+", text)


class BM25:
    """BM25 (variant='okapi') and BM25+ (variant='plus') written from scratch."""
    def __init__(self, docs_tokens, k1=1.5, b=0.75, delta=1.0, variant="okapi"):
        self.k1, self.b, self.delta, self.variant = k1, b, delta, variant
        self.docs_tf = [Counter(toks) for toks in docs_tokens]
        self.doc_len = np.array([len(toks) for toks in docs_tokens], dtype=float)
        self.avgdl = self.doc_len.mean()
        self.N = len(docs_tokens)
        df = Counter(t for toks in docs_tokens for t in set(toks))
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}

    def get_scores(self, query_tokens):
        scores = np.zeros(self.N)
        for t in query_tokens:
            if t not in self.idf:
                continue
            for i, tf_doc in enumerate(self.docs_tf):
                f = tf_doc.get(t, 0)
                if f == 0:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                part = f * (self.k1 + 1) / (f + norm)
                if self.variant == "plus":
                    part += self.delta
                scores[i] += self.idf[t] * part
        return scores


def rrf(rank_lists, k=60, weights=None, top_n=None):
    """rank_lists: list of rankings (doc ids, best first). top_n: only use the first N of each list."""
    weights = weights or [1.0] * len(rank_lists)
    scores = {}
    for w, ranking in zip(weights, rank_lists):
        for rank, doc_id in enumerate(ranking[:top_n] if top_n else ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores, key=scores.get, reverse=True), scores


def fixed_chunks(doc, size=128, overlap=20):
    enc = TOK(doc["text"], add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    chunks, step = [], size - overlap
    for start in range(0, len(offs), step):
        window = offs[start:start + size]
        a, b = window[0][0], window[-1][1]
        text = doc["text"][a:b].strip()
        chunks.append({"doc": doc["id"], "text": text, "return": text, "span": (a, b)})
        if start + size >= len(offs):
            break
    return chunks


def recursive_split(text, max_tokens=128, seps=("\n\n", "SENT", " ")):
    if n_tokens(text) <= max_tokens or not seps:
        return [text.strip()] if text.strip() else []
    sep, rest = seps[0], seps[1:]
    parts = SENT_SPLIT.split(text) if sep == "SENT" else text.split(sep)
    joiner = " " if sep in ("SENT", " ") else "\n\n"
    out, buf = [], ""
    for p in parts:
        if not p.strip():
            continue
        if n_tokens(p) > max_tokens:                 # piece itself too big -> recurse with smaller separators
            if buf: out.append(buf.strip()); buf = ""
            out.extend(recursive_split(p, max_tokens, rest))
        elif n_tokens(buf + joiner + p) <= max_tokens:
            buf = (buf + joiner + p) if buf else p
        else:
            out.append(buf.strip()); buf = p
    if buf.strip():
        out.append(buf.strip())
    return out


def sentences_of(text):
    return [s.strip() for s in SENT_SPLIT.split(text.replace("\n\n", " ")) if s.strip()]
