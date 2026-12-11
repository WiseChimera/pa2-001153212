import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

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

heaps_path = Path(__file__).parent.parent/"data"/"heaps.jsonl"
heaps_path.parent.mkdir(parents=True, exist_ok=True)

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
    run_path = Path(__file__).parent.parent / "runs" / tag
    run = {}
    with run_path.open("r", encoding="utf-8") as run_file:
        for line in run_file:
            parts = line.strip().split()
            if not parts:
                continue
            qid, _, doc_id, rank, score, run_tag = parts
            if qid not in run:
                run[qid] = []
            run[qid].append({"doc_id": doc_id, "rank": int(rank), "score": float(score), "run_tag": run_tag,})
    return run

def load_heaps_file():
    V_values = []
    T_values = []
    with open(heaps_path, "r", encoding="utf-8") as heaps_file:
        for line in heaps_file:

            entry = json.loads(line)

            V = entry[1][1][0]
            T = entry[1][1][1]

            V_values.append(V)
            T_values.append(T)

    return V_values, T_values

# Q1. Index statistics
# Q1.a How large is your index — vocabulary size, number of postings, size on disk — and how long does it take to build?
# Q1.b Does vocabulary growth follow Heaps' law on this corpus? What are the fitted parameters?
def Q1a():
    with stats_path.open("r", encoding="utf-8") as stats_file:
        stats = json.load(stats_file)
        vocab_size = stats["num_terms"]
        num_postings = stats["num_postings"]
        size_on_disk = stats["size_on_disk"]
        build_time = stats["build_seconds"]

    print(f"Vocab size: {vocab_size}")
    print(f"Number of postings: {num_postings}")
    print(f"Size on disk: {size_on_disk}")
    print(f"Build time: {build_time}")

def Q1b():
    V_values, T_values = load_heaps_file()

    log_V = np.log(V_values)
    log_T = np.log(T_values)

    beta, log_K = np.polyfit(log_T, log_V, 1)
    K = np.exp(log_K)

    print("K =", K)
    print("beta =", beta)

    plt.scatter(log_T, log_V, s=10)

    plt.plot(
        log_T,
        beta * log_T + log_K,
        color="red",
        label=f"V = {K:.2f} T^{beta:.2f}"
    )

    plt.xlabel("log(T)")
    plt.ylabel("log(V)")
    plt.title("Heaps' Law")
    plt.legend()

    plt.show()
    return

# Q2. Parameter tuning
# set up for retrieving values from eval.json
def load_eval_records(qrels_filter=None):
    if not eval_path.exists():
        return []
    with eval_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if qrels_filter is None:
        return records
    return [record for record in records if record.get("qrels", record.get("qrels_file")) == qrels_filter]

def parse_avg_metrics(record):
    metrics = {}
    avg_list = record.get("average_metrics", record.get("avg_metrics", []))
    for entry in avg_list:
        if ":" in entry:
            name, val = entry.split(":", 1)
            clean_name = name.replace("Average ", "").strip()
            try:
                metrics[clean_name] = float(val.strip())
            except ValueError:
                pass
    return metrics
# Q2.a How sensitive are BM25 (k1, b) and query likelihood (μ) to their parameters on the train topics?
# Q2.b How much of the gain from tuning survives on the test topics, and why?
def Q2a():
    # BM25
    evaluations = load_eval_records("train")

    heatmap_data = {}
    for result in evaluations:
        tag = result["tag"]
        if not tag.startswith("bm25_"):
            continue
        _, k1, b = tag.split("_")
        k1 = float(k1)
        b = float(b)
        ndcg = float(result["average_metrics"][2].split(": ")[1])

        heatmap_data[(b, k1)] = ndcg

    k1_values = sorted(set(k1 for _, k1 in heatmap_data.keys()))

    b_values = sorted(set(b for b, _ in heatmap_data.keys()))

    matrix = np.zeros((len(b_values), len(k1_values)))

    for i, b in enumerate(b_values):
        for j, k1 in enumerate(k1_values):
            matrix[i, j] = heatmap_data[(b, k1)]

    plt.figure(figsize=(8, 5))

    plt.imshow(matrix,origin="lower", aspect="auto", cmap="viridis")

    plt.colorbar(label="Average nDCG@10")

    plt.xticks(range(len(k1_values)), k1_values)

    plt.yticks(range(len(b_values)), b_values)

    # Add nDCG value to each cell
    for i in range(len(b_values)):
        for j in range(len(k1_values)):

            plt.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white")

    plt.xlabel("k1")
    plt.ylabel("b")
    plt.title("BM25 Parameter Sensitivity on Train Topics")
    plt.show()

    # QL
    evaluations = load_eval_records("train")
    
    mu_values = []
    ndcg_values = []

    for result in evaluations:

        tag = result["tag"]

        if not tag.startswith("ql_"):
            continue

        mu = int(tag.split("_")[1])

        ndcg = float(result["average_metrics"][2].split(": ")[1])

        mu_values.append(mu)
        ndcg_values.append(ndcg)

    pairs = sorted(zip(mu_values, ndcg_values))

    mu_values = [x[0] for x in pairs]
    ndcg_values = [x[1] for x in pairs]

    plt.figure(figsize=(8, 5))

    plt.plot(mu_values, ndcg_values, marker="o")

    for mu, ndcg in zip(mu_values, ndcg_values):
        plt.text(mu, ndcg, f"{ndcg:.3f}", ha="center", va="bottom")
    plt.xlabel("μ")
    plt.ylabel("Average nDCG@10")
    plt.title("Query Likelihood Sensitivity on Train Topics")
    plt.grid(True)
    plt.show()

def Q2b():
    records = load_eval_records(qrels_filter="train")

    latest_by_tag = {}
    for rec in records:
        tag = rec.get("tag", rec.get("run_tag"))
        if tag and (tag.startswith("bm25_") or tag.startswith("ql_")):
            latest_by_tag[tag] = rec

    print(f"\n{'Model':<20} {'P@10':<12} {'MAP@100':<12} {'nDCG@10':<12} {'MRR':<12} {'Judged@10':<12}")
    for tag in sorted(latest_by_tag.keys()):
        m = parse_avg_metrics(latest_by_tag[tag])
        print(
            f"{tag:<20} "
            f"{m.get('P@10', 0.0):<12.3f} "
            f"{m.get('MAP@100', 0.0):<12.3f} "
            f"{m.get('nDCG@10', 0.0):<12.3f} "
            f"{m.get('MRR', 0.0):<12.3f} "
            f"{m.get('Judged@10', 0.0):<12.3f}"
        )


# Q3. Model comparison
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

# Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?
def Q3a():
    models = ["tf-idf", "bm25_1.4_0.75", "ql_500"]
    qrels = load_qrels_test_file()
    # calculate & print metrics for each model over the qrels test 
    print(f"{'Model':<20} {'P@10':<12} {'MAP@100':<12} {'nDCG@10':<12} {'MRR':<12}")
    for tag in models:
        run = load_run_file(tag)
        p = avg_p_at_10(run, qrels)
        map_score = map_at_100(run, qrels)
        ndcg = avg_ndcg_at_10(run, qrels)
        mrr = avg_mrr(run, qrels)
        print(f"{tag:<20} "f"{p:<12.3f} "f"{map_score:<12.3f} "f"{ndcg:<12.3f} "f"{mrr:<12.3f}")

    return

# Q3.b Which differences are statistically significant, and how many queries account for each average difference?
def get_metric_scores(records, metric_name, tag):
    for record in records:
        if record["tag"] == tag:
            scores = {}
            for qid, metrics in record["per_query_metrics"].items():
                for metric in metrics:
                    if metric.startswith(metric_name + ":"):
                        scores[qid] = float(metric.split(": ")[1])
                        break
            return scores
    return {}

def Q3b():

    test_records = load_eval_records("test")
    bm25_ndcg = get_metric_scores(test_records,"nDCG@10", "bm25_1.4_0.75")
    tf_idf_ndcg = get_metric_scores(test_records, "nDCG@10", "tf-idf")
    ql_ndcg = get_metric_scores(test_records, "nDCG@10", "ql_500")

    common_queries = sorted(set(bm25_ndcg.keys()) & set(tf_idf_ndcg.keys()) & set(ql_ndcg.keys()))

    bm25_scores = [bm25_ndcg[qid] for qid in common_queries]
    tfidf_scores = [tf_idf_ndcg[qid] for qid in common_queries]
    ql_scores = [ql_ndcg[qid] for qid in common_queries]

    _, p_bm25_tfidf = ttest_rel(bm25_scores, tfidf_scores)
    _, p_bm25_ql = ttest_rel(bm25_scores, ql_scores)

    # BM25 vs TF-IDF
    bm25_tfidf_diff = [(qid, bm25_ndcg[qid] - tf_idf_ndcg[qid]) for qid in common_queries]
    bm25_tfidf_diff.sort(key=lambda x: x[1])

    # BM25 vs QL
    bm25_ql_diff = [(qid, bm25_ndcg[qid] - ql_ndcg[qid]) for qid in common_queries]
    bm25_ql_diff.sort(key=lambda x: x[1])

    # Report metrics
    print("BM25 vs TF-IDF p-value:", p_bm25_tfidf)
    print("BM25 vs QL p-value:", p_bm25_ql)

    print("Worst for BM25 vs TF-IDF:", bm25_tfidf_diff[0])
    print("Best for BM25 vs TF-IDF:", bm25_tfidf_diff[-1])

    print("Worst for BM25 vs QL:", bm25_ql_diff[0])
    print("Best for BM25 vs QL :", bm25_ql_diff[-1])

    # Plot BM25 vs TF-IDF
    queries = [qid for qid, diff in bm25_tfidf_diff]
    differences = [diff for qid, diff in bm25_tfidf_diff]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(differences)), differences)

    plt.axhline(0, color="black", linestyle="--")

    plt.xticks(
        range(len(queries)),
        queries,
        rotation=45
    )

    plt.ylabel("BM25 nDCG@10 - TF-IDF nDCG@10")
    plt.xlabel("Queries (sorted by difference)")
    plt.title("Per-query nDCG@10 Difference: BM25 vs TF-IDF")

    plt.bar(range(len(differences)), differences)
    plt.scatter([0, len(differences)-1], [differences[0], differences[-1]], color="red",zorder=5)

    plt.tight_layout()
    plt.show()

    # Plot BM25 vs QL
    queries = [qid for qid, diff in bm25_ql_diff]
    differences = [diff for qid, diff in bm25_ql_diff]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(differences)), differences)

    plt.axhline(0, color="black", linestyle="--")

    plt.xticks(
        range(len(queries)),
        queries,
        rotation=45
    )

    plt.ylabel("BM25 nDCG@10 - QL nDCG@10")
    plt.xlabel("Queries (sorted by difference)")
    plt.title("Per-query nDCG@10 Difference: BM25 vs Query Likelihood")

    plt.bar(range(len(differences)), differences)
    plt.scatter([0, len(differences)-1], [differences[0], differences[-1]], color="red",zorder=5)

    plt.tight_layout()
    plt.show()

# Q4. Pool bias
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

# judged@10
def avg_judged_at_10(run, qrels):
    judged_scores = []
    for qid in run:
        if qid not in qrels:
            continue
        judged = judged_at_10(run, qrels, qid)
        judged_scores.append(judged)
    return sum(judged_scores) / len(judged_scores)

# Q4.a What fraction of each model's top 10 was ever judged?
def Q4a():
    models = ["tf-idf", "bm25_1.4_0.75", "ql_500"]
    qrels = load_qrels_test_file()
    print(f"{'Model':<20} {'Judged@10':<12}")

    for tag in models:
        run = load_run_file(tag)
        judged_score = avg_judged_at_10(run, qrels)
        print(f"{tag:<20} {judged_score:.3f}")
    return

# Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?
def Q4b():
    tag = "tf-idf"

    run = load_run_file(tag)
    qrels = load_qrels_test_file()
    count = 0
    for qid in qrels:
        ranked_docs = run.get(qid, [])
        query_qrels = qrels[qid]

        for record in ranked_docs[:10]:
            doc_id = record["doc_id"]
            if doc_id not in query_qrels:
                print(f"QID: {qid} | Doc ID: {doc_id}")
                count += 1
                if count == 10:
                    return

# Q5. Failure analysis
# Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?
def Q5a():
    models = ["tf-idf", "bm25_1.4_0.75", "ql_500"]
    qrels = load_qrels_test_file()
    # finds top 3 worst topics for the 3 models
    for tag in models:
        run = load_run_file(tag)
        scores = []
        for qid in qrels:
            score = ndcg_at_10(run, qrels, qid)
            scores.append((qid, score))
        scores.sort(key=lambda x: x[1])
        print(f"\nWorst topics for {tag}:")
        for qid, score in scores[:3]:
            print(f"QID: {qid} | nDCG@10: {score:.3f}")
    return

# Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?
def Q5b():
    runs_qids = {"tf-idf_tb0.5": ["t06", "t42", "t41"], 
                 "bm25_1.4_0.75_tb0.5": ["t29", "t02", "t42"],
                 "ql_500_tb0.5": ["t40", "t02", "t42"],}

    qrels = load_qrels_test_file()

    for tag, qids in runs_qids.items():
        run = load_run_file(tag)
        print(f"\nResults for {tag}:")
        for qid in qids:
            score = ndcg_at_10(run, qrels, qid)
            print(f"QID: {qid} | nDCG@10: {score:.3f}")

    comparisons = {"tf-idf": [("t06", 0.000, 0.301), ("t42", 0.000, 0.637), ("t41", 0.046, 0.449)],
                   "bm25_1.4_0.75": [("t29", 0.452, 0.382), ("t02", 0.473, 0.952), ("t42", 0.561, 0.809)],
                   "ql_500": [("t40", 0.257, 0.191), ("t02", 0.514, 0.983), ("t42", 0.534, 0.711)],}

    for model, rows in comparisons.items():
        print(f"\nComparison for {model} vs {model}_tb0.5:")
        diffs = []
        for qid, before, after in rows:
            diff = after - before
            diffs.append(diff)
            print(f"  QID: {qid} | {before:.3f} -> {after:.3f} ({diff:+.3f})")
        print(f"  Mean delta (3 worst QIDs): {sum(diffs) / len(diffs):+.3f}")



    records = load_eval_records()

    baseline = next(
        record for record in records
        if record["tag"] == "ql_500"
    )

    fixed = next(
        record for record in records
        if record["tag"] == "ql_500_tb0.5"
    )

    rows = []

    for qid in sorted(baseline["per_query_metrics"]):
        before = baseline["per_query_metrics"][qid]["nDCG@10"]
        after = fixed["per_query_metrics"][qid]["nDCG@10"]

        rows.append((qid, before, after))

    print("\nResults for bm25_1.4_0.75 vs bm25_1.4_0.75_tb0.5:\n")

    print(f"{'QID':<6} {'Before':<8} {'After':<8} {'Delta':<8}")
    print("-" * 35)

    for qid in sorted(baseline["per_query_metrics"]):
        before = baseline["per_query_metrics"][qid]["nDCG@10"]
        after = fixed["per_query_metrics"][qid]["nDCG@10"]
        delta = after - before

        print(f"{qid:<6} {before:<8.3f} {after:<8.3f} {delta:+.3f}")
    
    return


## --Running Q1a--
print("--------Running Q1a--------")
#Q1a()

## --Running Q1b--
print("--------Running Q1b--------")
#Q1b()

## --Running Q2a--
print("--------Running Q2a--------")
#Q2a()


## --Running Q2b--
print("--------Running Q2b--------")
#Q2b()

## --Running Q3a--
print("--------Running Q3a--------")
#Q3a()

## --Running Q3b--
print("--------Running Q3b--------")
#Q3b()

## --Running Q4a--
print("--------Running Q4a--------")
#Q4a()

## --Running Q4b--
print("--------Running Q4b--------")
#Q4b()

## --Running Q2a--
print("--------Running Q5a--------")
#Q5a()

## --Running Q5b--
print("--------Running Q5b--------")
Q5b()
