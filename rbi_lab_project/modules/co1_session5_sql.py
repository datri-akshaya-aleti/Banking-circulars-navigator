"""CO-1 Session 5: find where each question fails, and answer counting questions with SQL."""
import re, sqlite3
from common import *

docs = load_docs()
questions, question_set = load_questions(docs)
index = Index(chunk_all(docs))
ids = {d["id"] for d in docs}

samples = []
for q in questions:
    top50 = [index.chunks[i]["doc"] for i in index.dense(q["question"])]
    if q["doc"] not in ids:
        stage = "corpus: document not loaded"
    elif q["doc"] not in top50:
        stage = "candidates: not retrieved"
    elif q["doc"] not in top50[:5]:
        stage = "ranking: not in top 5"
    else:
        continue
    samples.append({"question": q["question"], "output": stage})

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE directions (file TEXT, title TEXT, year INTEGER)")
db.executemany("INSERT INTO directions VALUES (?,?,?)", [(d["id"], d["title"], int(d["id"][:4])) for d in docs])

question = "How many directions were issued in 2025?"
sql = llm("Write one SQLite SELECT query and nothing else. Table directions(file, title, year). " + question)
sql = re.sub(r"```(sql)?", "", sql).strip().rstrip(";")
if not sql.lower().startswith("select") or ";" in sql:   # read-only check
    result = "Query rejected"
else:
    try:
        result = db.execute(sql).fetchall()[:20]
    except sqlite3.Error as error:
        result = f"SQL error: {error}"
samples.append({"question": question + " (loaded files only)", "output": f"{sql}\n{result}"})
save("co1_session5", "CO-1 Session 5: Failures and SQL", [], samples)
