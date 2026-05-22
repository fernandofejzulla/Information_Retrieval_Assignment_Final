import os
import urllib.request
from itertools import combinations
from ranx import Qrels, Run, fuse, evaluate

# === UPDATE THIS to your local folder ===
RUNS_DIR = "/Users/fernandofejzulla/Desktop/Spring_Semester_'26/Infromation_Retrieval/Assignment/runs"
# =========================================

run_paths = {
    "MiniLM":        os.path.join(RUNS_DIR, "ranking_MiniLM.run"),
    "TinyBERT":      os.path.join(RUNS_DIR, "ranking_TinyBert.run"),
    "distilroberta": os.path.join(RUNS_DIR, "ranking_distilroberta.run"),
}

# Download TREC DL'19 qrels (only first time)
qrels_path = os.path.join(RUNS_DIR, "qrels.txt")
if not os.path.exists(qrels_path):
    url = "https://trec.nist.gov/data/deep/2019qrels-pass.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(qrels_path, "wb") as out:
        out.write(response.read())
    print(f"Downloaded qrels to {qrels_path}")

# Load qrels and runs
qrels = Qrels.from_file(qrels_path, kind="trec")
runs = {}
for name, path in run_paths.items():
    run = Run.from_file(path, kind="trec")
    run.name = name
    runs[name] = run

# Apply 5 fusion methods (Task 2)
fusion_methods = ["sum", "mnz", "rrf", "bordafuse", "isr"]
fused_runs = {}
for method in fusion_methods:
    fused = fuse(runs=list(runs.values()), norm="min-max", method=method)
    fused.name = f"Fusion-{method}"
    fused_runs[method] = fused

metrics = ["ndcg@10", "recall@100", "map@1000"]

# Print Task 2 results
print(f"\n{'Model':<25} {'NDCG@10':<10} {'Recall@100':<12} {'MAP@1000':<10}")
print("-" * 60)
for name, run in runs.items():
    scores = evaluate(qrels, run, metrics)
    print(f"{name:<25} {scores['ndcg@10']*100:<10.2f} "
          f"{scores['recall@100']*100:<12.2f} {scores['map@1000']*100:<10.2f}")
print("-" * 60)
for method, run in fused_runs.items():
    scores = evaluate(qrels, run, metrics)
    print(f"Fusion-{method:<19} {scores['ndcg@10']*100:<10.2f} "
          f"{scores['recall@100']*100:<12.2f} {scores['map@1000']*100:<10.2f}")

# Task 3: pairwise RRF fusion
print(f"\nPairwise RRF fusion (Task 3)")
print(f"{'Combination':<40} {'NDCG@10':<10} {'Recall@100':<12} {'MAP@1000':<10}")
print("-" * 75)
for (name_a, run_a), (name_b, run_b) in combinations(runs.items(), 2):
    fused = fuse(runs=[run_a, run_b], norm="min-max", method="rrf")
    label = f"RRF({name_a} + {name_b})"
    scores = evaluate(qrels, fused, metrics)
    print(f"{label:<40} {scores['ndcg@10']*100:<10.2f} "
          f"{scores['recall@100']*100:<12.2f} {scores['map@1000']*100:<10.2f}")