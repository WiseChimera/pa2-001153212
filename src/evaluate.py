import json
import math
from pathlib import Path
import argparse

# File paths
qrels_train_path = Path(__file__).parent.parent/"data"/"qrels.train.txt"
qrels_train_path.parent.mkdir(parents=True, exist_ok=True)

qrels_test_path = Path(__file__).parent.parent/"data"/"qrels.test.txt"
qrels_test_path.parent.mkdir(parents=True, exist_ok=True)

eval_path = Path(__file__).parent.parent/"artifacts"/"eval.json"
eval_path.parent.mkdir(parents=True, exist_ok=True)

topics_path = Path(__file__).parent.parent/"data"/"topics.jsonl"

# Dump eval file
def dump_eval_file(tag, qrels, per_query_metrics, avg_metrics):
    record = {"tag": tag, "qrels": qrels, "per_query_metrics": per_query_metrics, "average_metrics": avg_metrics}
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as f:
            evaluations = json.load(f)
    else:
        evaluations = []

    evaluations.append(record)

    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(evaluations, f, indent=2)

# Read run file
def load_run_file(tag):
    run_path = Path(__file__).parent.parent/"runs"/"{}".format(tag)
    run_path.parent.mkdir(parents=True, exist_ok=True)

    run = {}
    with run_path.open("r", encoding="utf-8") as run_file:
        for line in run_file:
            qid, _, doc_id, rank, score, run_tag = line.strip().split()
            if qid not in run:
                run[qid] = []
            run[qid].append({"doc_id": doc_id, "rank": int(rank), "score": float(score), "run_tag": run_tag})
    return run

# Read qrels train file
def load_qrels_train_file():
    qrels = {}
    with open(qrels_train_path, "r", encoding="utf-8") as qrels_train_file:
        for line in qrels_train_file:
            qid, place_holder, doc_id, rel = line.strip().split()
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][doc_id] = int(rel)
    return qrels

def load_qrels_test_file():
    qrels = {}
    with open(qrels_test_path, "r", encoding="utf-8") as qrels_test_file:
        for line in qrels_test_file:
            qid, place_holder, doc_id, rel = line.strip().split()
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][doc_id] = int(rel)
    return qrels   

def get_num_queries():
    with topics_path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file)

# Compute metrics

# Per-query
# Precision@k
def p_at_k(run, qrels, qid, k):
    relevant = 0

    for record in run[qid][:k]:
        doc_id = record["doc_id"]

        if qid not in qrels:
            continue

        if qrels[qid].get(doc_id, 0) >= 1:
            relevant += 1

    return relevant / k

# Precision@10
def p_at_10(run, qrels, qid):
    return p_at_k(run, qrels, qid, 10)

# Average Precision@100
def AP_at_100(run, qrels, qid):
    relevant = 0
    precision_sum = 0
    query_qrels = qrels.get(qid, {})

    total_relevant = 0
    for rel in query_qrels.values():
        if rel >= 1:
            total_relevant += 1

    if total_relevant == 0:
        return 0.0

    for rank, record in enumerate(run.get(qid, [])[:100], start=1):
        doc_id = record["doc_id"]

        if query_qrels.get(doc_id, 0) >= 1:
            relevant += 1
            precision_sum += p_at_k(run, qrels, qid, rank)

    return precision_sum / total_relevant

# MAP@100
def map_at_100(run, qrels):
    ap_scores = []

    for qid in run:
        if qid in qrels:
            ap = AP_at_100(run, qrels, qid)
            ap_scores.append(ap)

    if not ap_scores:
        return 0.0

    return sum(ap_scores) / len(ap_scores)

# DCG@10
def DCG_at_10(run, qrels, qid):
    dcg = 0

    for rank, record in enumerate(run.get(qid, [])[:10], start=1):
        doc_id = record["doc_id"]
        rel = qrels.get(qid, {}).get(doc_id, 0)

        dcg += (2**rel - 1) / math.log2(rank + 1)

    return dcg


# IDCG@10
def IDCG_at_10(qrels, qid):
    # Sort relevance scores from highest to lowest
    relevance_scores = sorted(qrels.get(qid, {}).values(), reverse=True)
    idcg = 0

    for rank, rel in enumerate(relevance_scores[:10], start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)

    return idcg


# nDCG@10 = DCG@10 / IDCG@10
def ndcg_at_10(run, qrels, qid):
    dcg = DCG_at_10(run, qrels, qid)
    idcg = IDCG_at_10(qrels, qid)

    if idcg == 0:
        return 0.0

    return dcg / idcg

# MRR
def mrr(run, qrels, qid):
    # For each document starting at rank 1
    # determine if it is relevant through qrels.train
    # loop until first relevant document is found
    # divide 1 / rank of first relevant document
    for rank, record in enumerate(run[qid], start=1):
        doc_id = record["doc_id"]
        if qid not in qrels:
            continue
        if qrels[qid].get(doc_id, 0) > 0:
            rr = 1/rank
            break
    else:
        rr = 0

    return rr
    
# judged@10
# What percent of top 10 documents have a judgement rating
def judged_at_10(run, qrels, qid):
    judged = 0
    for record in run[qid][:10]:
        doc_id = record["doc_id"]
        if qid not in qrels:
            continue
        if doc_id in qrels[qid]:
            judged += 1

    return judged / 10

# Averaged
# P@10
def avg_p_at_10(run, qrels):
    p_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        p = p_at_10(run, qrels, qid)
        p_scores.append(p)
    return sum(p_scores) / len(p_scores)

# MAP top 100
def avg_map_at_100(run, qrels):
    map_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        map = map_at_100(run, qrels)
        map_scores.append(map)
    return sum(map_scores) / len(map_scores)

# nDCG@10
def avg_ndcg_at_10(run, qrels):
    ndcg_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        ndcg = ndcg_at_10(run, qrels, qid)
        ndcg_scores.append(ndcg)
    return sum(ndcg_scores) / len(ndcg_scores)

# MRR
def avg_mrr(run, qrels):
    rr_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        rr = mrr(run, qrels, qid)
        rr_scores.append(rr)
    return sum(rr_scores) / len(rr_scores)

# judged@10
def avg_judged_at_10(run, qrels):
    judged_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        judged = judged_at_10(run, qrels, qid)
        judged_scores.append(judged)
    return sum(judged_scores) / len(judged_scores)

# Write to eval file
# run tag, qrels file, mean of each metric, per query values
def write_eval_file(run_tag, qrels_file, avg_metrics, per_query_metrics):
    record = {"run_tag": run_tag, "qrels_file": qrels_file, "avg_metrics": avg_metrics, "per_query_metrics": per_query_metrics}
    with eval_path.open("a", encoding="utf-8") as eval_file:
        eval_file.write(json.dumps(record, ensure_ascii=False) + "\n")

# Accept user commandline input
parser = argparse.ArgumentParser(description="Evaluate Run")
parser.add_argument("--run", type=str, help="Run tag")
parser.add_argument("--qrels", type=float, help="Train or test")
args = parser.parse_args()

# Select run file 
if not args.run:
    while True:
        try:
            args.run = input("Select run file (ex bm25_1.2_0.75): ")
            break
        except ValueError:
            print("Invalid input")

# Select qrels file
if not args.qrels:
    while True:
        try:
            args.qrels = input("Select qrels file (train/test): ").lower()
            break
        except ValueError:
            print("Invalid input")

# Load selected run and qrels files
run = load_run_file(args.run)
if args.qrels == "train":
    qrels = load_qrels_train_file()
if args.qrels == "test":
    qrels = load_qrels_test_file()

# Find per_query_metrics
per_query_metrics = {}
for qid in run:
    if qid not in qrels:
        continue
    per_query_metrics[qid] = []
    per_query_metrics[qid].append("P@10: " + str(p_at_10(run, qrels, qid)))
    per_query_metrics[qid].append("MAP@100: " + str(map_at_100(run, qrels)))
    per_query_metrics[qid].append("nDCG@10: " + str(ndcg_at_10(run, qrels, qid)))
    per_query_metrics[qid].append("MRR: " + str(mrr(run, qrels, qid)))
    per_query_metrics[qid].append("Judged@10: " + str(judged_at_10(run, qrels, qid)))

# Find average_metrics
avg_metrics = []
avg_metrics.append("Average P@10: " + str(avg_p_at_10(run, qrels)))
avg_metrics.append("Average MAP@100: " + str(avg_map_at_100(run, qrels)))
avg_metrics.append("Average nDCG@10: " + str(avg_ndcg_at_10(run, qrels)))
avg_metrics.append("Average MRR: " + str(avg_mrr(run, qrels)))
avg_metrics.append("Average Judged@10: " + str(avg_judged_at_10(run, qrels)))

# Dump into eval file
dump_eval_file(args.run, args.qrels, per_query_metrics, avg_metrics)
