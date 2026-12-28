# RBI lab project

    py -m pip install -r requirements.txt
    py run_all.py
    py -m streamlit run frontend/app.py

Gold questions go in eval/questions.jsonl, one per line ("doc" is the exact PDF file name):

    {"question": "...", "doc": "file_name.pdf"}

Done: all CO-1 sessions in use, CO-2 Sessions 1-5, CO-3 Sessions 1, 2, 5, 6.
Not yet: CO-2 Session 6.
Neo4j (optional): start it, then  set NEO4J_PASSWORD=yourpassword
