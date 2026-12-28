"""CO-3 Session 5: load the graph into Neo4j and query it. Needs Neo4j running."""
import os, re
from common import *

def extract_cypher(reply):   # from the lab
    m = re.search(r"```(?:cypher)?\s*(.*?)```", reply, flags=re.S | re.I)
    cy = m.group(1) if m else reply
    cy = re.sub(r"^\s*Cypher:\s*", "", cy.strip(), flags=re.I)
    return cy.strip().rstrip(";")

password = os.environ.get("NEO4J_PASSWORD")
if not password:
    print("Skipping Neo4j: set the NEO4J_PASSWORD variable first.")
    raise SystemExit(0)

from neo4j import GraphDatabase, READ_ACCESS
edges = json.loads((ROOT / "results" / "graph.json").read_text(encoding="utf-8"))
driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", password))
with driver.session() as session:
    for e in edges:
        session.run(f"MERGE (a:Circular {{id: $s}}) MERGE (b:Reference {{id: $t}}) MERGE (a)-[:{e['relation']}]->(b)",
                    s=e["source"], t=e["target"])

question = "Which references are superseded, and by which document?"
query = extract_cypher(llm(
    "Write one read-only Cypher query. Schema: (:Circular {id})-[:SUPERSEDES|AMENDS|MENTIONS|APPLIES_TO]->(:Reference {id}). "
    f"Question: {question}"))
template = "MATCH (a:Circular)-[:SUPERSEDES]->(b) RETURN a.id, b.id LIMIT 20"
if re.search(r"\b(create|merge|delete|set|remove|drop|call|load)\b", query, re.I):
    query = template

with driver.session(default_access_mode=READ_ACCESS) as session:
    try:
        rows = [r.data() for r in session.run(query)][:20]
    except Exception:
        query = template
        rows = [r.data() for r in session.run(query)]
save("co3_s5_neo4j", "CO-3 Session 5: Neo4j", [],
     [{"question": question, "output": query + "\n\n" + json.dumps(rows, indent=2)}])
