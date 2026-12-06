import json
from pathlib import Path

# File paths
qrels_train_path = Path(__file__).parent.parent/"data"/"qrels.train.txt"
qrels_train_path.parent.mkdir(parents=True, exist_ok=True)

qrels_test_path = Path(__file__).parent.parent/"data"/"qrels.test.txt"
qrels_test_path.parent.mkdir(parents=True, exist_ok=True)

eval_path = Path(__file__).parent.parent/"artifacts"/"eval.json"
eval_path.parent.mkdir(parents=True, exist_ok=True)

# Read run file
def load_run_file(tag):
    run_path = Path(__file__).parent.parent/"runs"/"{}".format(tag)
    run_path.parent.mkdir(parents=True, exist_ok=True)

    run = {}
    with run_path.open("r", encoding="utf-8") as run_file:
        for line in run_file:
            run["qid"].append(line)

    return run

# Read qrels train file
def load_qrels_train_file():
    qrels_train = {}
    with qrels_train_path.open("r", encoding="utf-8") as qrels_train_file:
        for line in qrels_train_file:
            qrels_train[0].append(line)

    return qrels_train

# Compute metrics

# Per-query
# P@10
# MAP top 100
# nDCG@10
# MRR
# judged@10


# Averaged
# P@10
# MAP top 100
# nDCG@10
# MRR
# judged@10

# Write to eval file
# run tag, qrels file, mean of each metric, per query values
def write_eval_file(run_tag, qrels_file, avg_metrics, per_query_metrics):
    record = {"run_tag": run_tag, "qrels_file": qrels_file, "avg_metrics": avg_metrics, "per_query_metrics": per_query_metrics}
    with eval_path.open("a", encoding="utf-8") as eval_file:
        eval_file.write(json.dumps(record, ensure_ascii=False) + "\n")
