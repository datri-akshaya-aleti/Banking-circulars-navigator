"""Dashboard: home, one page per module, comparison and question page."""
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules"))

st.set_page_config(page_title="RBI Circulars Navigator", layout="wide",
                   initial_sidebar_state="expanded")
# hide the Deploy button
st.markdown('<style>[data-testid="stAppDeployButton"], .stDeployButton {display: none;}</style>',
            unsafe_allow_html=True)

results = {}
for path in sorted((ROOT / "results").glob("*.result.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    results[data["title"]] = data

NAMES = {
    "CO-1 Naive RAG": "Basic search and answer",
    "CO-1: Five failure probes": "Tricky questions test",
    "CO-1 Session 5: Failures and SQL": "Failures and counting",
    "CO-1 Session 2: RAG vs long context": "Search vs long document",
    "CO-1: Context recall": "Did we find enough?",
    "Session 1: BM25": "Keyword search",
    "Session 2: Dense": "Meaning search",
    "Session 3: Hybrid fusion": "Keyword + meaning",
    "Session 4: Chunking": "Ways of splitting documents",
    "Session 5: Reranking": "Re-sorting results",
    "CO-3 Session 1: Graph": "Links between rules",
    "CO-3 Session 2: Extraction": "Links found by the model",
    "CO-3 Session 5: Neo4j": "Graph database",
    "CO-3 Session 6: Graph + vector": "Search with links",
}
labels = {NAMES.get(title, title): title for title in results}

st.sidebar.title("RBI Navigator")
page = st.sidebar.radio("Go to", ["Ask a question", "Home", "Data (EDA)", "Comparison"] + list(labels))
page = labels.get(page, page)


def show_warning(rows):
    if any(row["question_set"] != "gold" for row in rows):
        st.caption("Trial scores: they only show that the code runs, not how accurate it is.")


if page == "Home":
    st.title("RBI Circulars Navigator")
    st.write("Search and compare retrieval methods on RBI Master Directions.")
    a, b = st.columns(2)
    a.metric("Modules with results", len(results))
    cached = sorted((ROOT / "results").glob("docs_*.json"), key=lambda p: p.stat().st_mtime)
    if cached:
        b.metric("Documents (latest run)", len(json.loads(cached[-1].read_text(encoding="utf-8"))))
    st.subheader("Finished modules")
    for title in results:
        st.write("•", title)

elif page == "Data (EDA)":
    report = Path(__file__).parent / "eda.html"
    if report.exists():
        import streamlit.components.v1 as components
        components.html(report.read_text(encoding="utf-8"), height=700, scrolling=True)
        st.divider()
    st.title("The Master Directions used here")
    from common import DATA_DIR
    files = sorted(DATA_DIR.rglob("*.pdf"))
    if not files:
        st.error(f"No PDFs found in {DATA_DIR}")
        st.stop()
    st.write("RBI Master Directions in PDF form. A Master Direction brings the rules on one subject together.")
    data = pd.DataFrame([{"title": f.stem.split("_", 3)[-1], "year": f.name[:4],
                          "size_mb": f.stat().st_size / 1e6} for f in files])
    a, b, c = st.columns(3)
    a.metric("Documents", len(data))
    b.metric("Total size (MB)", round(data["size_mb"].sum()))
    c.metric("Years covered", f"{data['year'].min()} to {data['year'].max()}")
    st.subheader("Documents per year (from file names)")
    st.bar_chart(data.groupby("year").size())
    st.subheader("Common topics (words in titles, can overlap)")
    topics = {"KYC": "kyc|know.your.customer", "Lending / credit": "lending|credit|loan",
              "NBFC": "nbfc|non.banking", "Co-operative banks": "co.?operative",
              "Foreign exchange": "foreign|fema|export|import", "Payments": "payment|card|wallet"}
    st.bar_chart(pd.Series({name: int(data["title"].str.contains(p, case=False).sum())
                            for name, p in topics.items()}), horizontal=True)
    st.subheader("Largest documents")
    st.dataframe(data.nlargest(10, "size_mb"), hide_index=True)

    st.subheader("Profile of 50 sample documents")
    if st.button("Read 50 PDFs (takes a few minutes)"):
        from pypdf import PdfReader
        rows = []
        bar = st.progress(0.0)
        sample = files[::max(1, len(files) // 50)][:50]
        for number, pdf in enumerate(sample, start=1):
            try:
                texts = [p.extract_text() or "" for p in PdfReader(pdf).pages]
                rows.append({"file": pdf.name, "pages": len(texts),
                             "words": sum(len(t.split()) for t in texts),
                             "pages_without_text": sum(len(t.strip()) < 20 for t in texts)})
            except Exception as error:
                st.write("Could not read", pdf.name, error)
            bar.progress(number / len(sample))
        pd.DataFrame(rows).to_csv(ROOT / "results" / "profile_50.csv", index=False)
    saved = ROOT / "results" / "profile_50.csv"
    if saved.exists():
        profile = pd.read_csv(saved)
        a, b, c = st.columns(3)
        a.metric("Average pages", round(profile["pages"].mean(), 1))
        b.metric("Average words", round(profile["words"].mean()))
        c.metric("Pages without text (possible scans)", int(profile["pages_without_text"].sum()))
        st.bar_chart(profile["pages"])
        st.dataframe(profile, hide_index=True)

elif page == "Comparison":
    st.title("Comparison")
    rows = [{**row, "module": title} for title, data in results.items()
            for row in data["rows"] if "recall@5" in row]
    if not rows:
        st.info("No search results yet.")
    else:
        show_warning(rows)
        table = pd.DataFrame(rows)
        table["label"] = table["module"] + " / " + table["method"]
        chosen = st.multiselect("Methods to compare", list(table["label"]), default=list(table["label"]))
        table = table[table["label"].isin(chosen)]
        if st.button("Compare") and len(table):
            st.dataframe(table.drop(columns="label"), hide_index=True)
            chart = table.set_index("label")
            st.subheader("Quality (higher is better)")
            st.bar_chart(chart[["recall@5", "mrr@10", "ndcg@10"]], stack=False, horizontal=True)
            st.subheader("Search time in ms (lower is better)")
            st.bar_chart(chart["latency_ms"], horizontal=True)

elif page == "Ask a question":
    st.title("Ask a question")

    @st.cache_resource(show_spinner="Building the search index (takes a few minutes the first time)...")
    def get_index():
        from common import Index, chunk_all, load_docs
        return Index(chunk_all(load_docs()))

    question = st.text_input("Type your question about RBI rules")
    if st.button("Ask") and question:
        from common import answer
        index = get_index()
        with st.spinner("Searching the documents..."):
            hits = index.rerank(question)[:5]
        st.subheader("Retrieved from your documents")
        for number, i in enumerate(hits, start=1):
            chunk = index.chunks[i]
            title = Path(chunk["doc"]).stem.split("_", 3)[-1]
            with st.expander(f"{number}. {title}", expanded=number == 1):
                st.text(chunk["text"])
                st.caption("File: " + chunk["doc"])
        st.subheader("Answer")
        with st.spinner("Writing the answer (slow on a laptop)..."):
            reply, _ = answer(index, lambda q: hits, question)
        st.write(reply)

else:
    data = results[page]
    st.title(NAMES.get(page, page))
    if data["rows"]:
        show_warning(data["rows"])
        st.dataframe(pd.DataFrame(data["rows"]).drop(columns="question_set"), hide_index=True)
    for sample in data["samples"]:
        with st.expander(sample["question"]):
            st.write(sample["output"])