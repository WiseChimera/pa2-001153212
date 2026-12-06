## Q1. Index statistics

### Q1.a How large is your index — vocabulary size, number of postings, size on disk — and how long does it take to build?

[placeholder]

### Q1.b Does vocabulary growth follow Heaps' law on this corpus? What are the fitted parameters?

[placeholder]

## Q2. Parameter tuning

### Q2.a How sensitive are BM25 (k1, b) and query likelihood (μ) to their parameters on the train topics?

[placeholder]

### Q2.b How much of the gain from tuning survives on the test topics, and why?

[placeholder]

## Q3. Model comparison

### Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?

[placeholder]

### Q3.b Which differences are statistically significant, and how many queries account for each average difference?

[placeholder]

## Q4. Pool bias

### Q4.a What fraction of each model's top 10 was ever judged?

[placeholder]

### Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?

[placeholder]

## Q5. Failure analysis

### Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?

[placeholder]

### Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?

[placeholder]
