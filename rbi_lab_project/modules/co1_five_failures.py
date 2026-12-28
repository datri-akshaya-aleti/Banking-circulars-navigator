"""CO-1: five probe questions that tend to break naive RAG. Read each answer and judge it."""
from common import *

index = Index(chunk_all(load_docs()))
probes = {
    "out of scope": "What will RBI announce next month?",
    "exact identifier": "Which direction carries the reference number DOR.AML.REC.1/14.01.001?",
    "many documents": "Which directions on KYC apply to banks and to NBFCs?",
    "outdated rule": "What is the current KYC updation period for low risk customers?",
    "counting": "How many directions were issued on digital lending in 2025?",
}
samples = []
for failure, question in probes.items():
    reply, evidence = answer(index, index.dense, question)
    samples.append({"question": f"{failure}: {question}", "output": f"{reply}\n\nEvidence:\n{evidence[:1200]}"})
save("co1_five_failures", "CO-1: Five failure probes", [], samples)
