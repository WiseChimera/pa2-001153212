import json
import math
from pathlib import Path

# Create paths
stats_path = Path(__file__).parent.parent/"artifacts"/"index_stats.json"
stats_path.parent.mkdir(parents=True, exist_ok=True)

qrels_train_path = Path(__file__).parent.parent/"data"/"qrels.train.txt"
qrels_train_path.parent.mkdir(parents=True, exist_ok=True)

qrels_test_path = Path(__file__).parent.parent/"data"/"qrels.test.txt"
qrels_test_path.parent.mkdir(parents=True, exist_ok=True)

eval_path = Path(__file__).parent.parent/"artifacts"/"eval.json"
eval_path.parent.mkdir(parents=True, exist_ok=True)

topics_path = Path(__file__).parent.parent/"data"/"topics.jsonl"

def load_qrels_test_file():
    qrels = {}
    with open(qrels_test_path, "r", encoding="utf-8") as qrels_test_file:
        for line in qrels_test_file:
            qid, place_holder, doc_id, rel = line.strip().split()
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][doc_id] = int(rel)
    return qrels

def load_run_file(tag):
    run_path = Path(__file__).parent.parent/"runs"/"{}".format(tag)
    run_path.parent.mkdir(parents=True, exist_ok=True)

    run = {}
    with run_path.open("r", encoding="utf-8") as run_file:
        for line in run_file:
            record = json.loads(line)
            qid = record["qid"]
            if qid not in run:
                run[qid] = []
            run[qid].append(record)
    return run

# Q1. Index statistics
# Q1.a How large is your index — vocabulary size, number of postings, size on disk — and how long does it take to build?
# Q1.b Does vocabulary growth follow Heaps' law on this corpus? What are the fitted parameters?
def Q1a():
    with stats_path.open("r", encoding="utf-8") as stats_file:
        stats = json.load(stats_file)
        vocab_size = stats["num_terms"]
        num_postings = stats["num_postings"]
        size_on_disk = stats["size_on_disk"]
        build_time = stats["build_time"]

    print(f"Vocab size: {vocab_size}")
    print(f"Number of postings: {num_postings}")
    print(f"Size on disk: {size_on_disk}")
    print(f"Build time: {build_time}")

def Q1b():
    return


# Q2. Parameter tuning
# Q2.a How sensitive are BM25 (k1, b) and query likelihood (μ) to their parameters on the train topics?
# Q2.b How much of the gain from tuning survives on the test topics, and why?
def Q2a():
    return

def Q2b():
    return

# Q3. Model comparison
# Precision@k
def p_at_k(tag, qid, k):
    run = load_run_file(tag)
    qrels = load_qrels_test_file()

    relevant = 0

    for record in run[qid][:k]:
        doc_id = record["doc_id"]

        if qrels[qid].get(doc_id, 0) >= 1:
            relevant += 1

    return relevant / k


# Precision@10
def p_at_10(tag, qid):
    return p_at_k(tag, qid, 10)


# Average Precision@100
def AP_at_100(tag, qid):
    run = load_run_file(tag)
    qrels = load_qrels_test_file()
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
            precision_sum += p_at_k(tag, qid, rank)

    return precision_sum / total_relevant


# MAP@100
def map_at_100(tag):
    run = load_run_file(tag)
    qrels = load_qrels_test_file()
    ap_scores = []

    for qid in run:
        if qid in qrels:
            ap = AP_at_100(tag, qid)
            ap_scores.append(ap)

    if not ap_scores:
        return 0.0

    return sum(ap_scores) / len(ap_scores)

# DCG@10
def DCG_at_10(tag, qid):
    run = load_run_file(tag)
    qrels = load_qrels_test_file()

    dcg = 0

    for rank, record in enumerate(run.get(qid, [])[:10], start=1):
        doc_id = record["doc_id"]
        rel = qrels.get(qid, {}).get(doc_id, 0)

        dcg += (2**(rel - 1)) / math.log2(rank + 1)

    return dcg


# IDCG@10
def IDCG_at_10(qid):
    qrels = load_qrels_test_file()

    # Sort relevance scores from highest to lowest
    relevance_scores = sorted(qrels.get(qid, {}).values(), reverse=True)
    idcg = 0

    for rank, rel in enumerate(relevance_scores[:10], start=1):
        idcg += (2**(rel - 1)) / math.log2(rank + 1)

    return idcg


# nDCG@10 = DCG@10 / IDCG@10
def nDCG_at_10(tag, qid):
    dcg = DCG_at_10(tag, qid)
    idcg = IDCG_at_10(qid)

    if idcg == 0:
        return 0.0

    return dcg / idcg

# MRR
def mrr(tag, qid):
    run = load_run_file(tag)
    qrels = load_qrels_test_file()
    # Read run file
    # load qrels file
    # For each document starting at rank 1
    # determine if it is relevant through qrels.train
    # loop until first relevant document is found
    # divide 1 / rank of first relevant document
    for rank, record in enumerate(run[qid], start=1):
        doc_id = record["doc_id"]
        if qrels[qid].get(doc_id, 0) > 0:
            rr = 1/rank
            break
    else:
        rr = 0

    return rr

# Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?
def Q3a():
    models = {"tf-idf", "bm25", "ql"}
    qrels = load_qrels_test_file()
    # calculate & print metrics for each model over the qrels test 
    return

# Q3.b Which differences are statistically significant, and how many queries account for each average difference?
def Q3b():
    return

# Q4. Pool bias
# Q4.a What fraction of each model's top 10 was ever judged?
# Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?
def Q4a():
    return

def Q4b():
    return

# Q5. Failure analysis
# Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?
# Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?
def Q5a():
    return

def Q5b():
    return

## --Running Q1a--
print("Running Q1a")
Q1a()

## --Running Q1b--
print("Running Q1b")
Q1b()

## --Running Q2a--
print("Running Q2a")
Q2a()

## --Running Q2b--
print("Running Q2b")
Q2b()

## --Running Q3a--
print("Running Q3a")
Q3a()

## --Running Q3b--
print("Running Q3b")
Q3b()

## --Running Q4a--
print("Running Q4a")
Q4a()

## --Running Q4b--
print("Running Q4b")
Q4b()

## --Running Q2a--
print("Running Q2a")
Q2a()

## --Running Q5b--
print("Running Q5b")
Q5b()