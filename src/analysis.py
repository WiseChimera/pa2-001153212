import json
from pathlib import Path

# Create paths
stats_path = Path(__file__).parent.parent/"artifacts"/"index_stats.json"
stats_path.parent.mkdir(parents=True, exist_ok=True)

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


# Q2. Parameter tuning
# Q2.a How sensitive are BM25 (k1, b) and query likelihood (μ) to their parameters on the train topics?
# Q2.b How much of the gain from tuning survives on the test topics, and why?


# Q3. Model comparison
# Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?
# Q3.b Which differences are statistically significant, and how many queries account for each average difference?


# Q4. Pool bias
# Q4.a What fraction of each model's top 10 was ever judged?
# Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?


# Q5. Failure analysis
# Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?
# Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?


## --Running Q1a--
print("Running Q1a")
Q1a()