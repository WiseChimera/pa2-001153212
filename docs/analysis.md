## Q1. Index statistics

### Q1.a How large is your index — vocabulary size, number of postings, size on disk — and how long does it take to build?

Vocab size: 27054
Number of postings: 560742
Size on disk: 17286697
Build time: 116.94686220004223

Although other variables remain consistent, build time changes between runs.

### Q1.b Does vocabulary growth follow Heaps' law on this corpus? What are the fitted parameters?

Vocabulary growth losely follows Heaps' law on the corpus. For tracking vocabulary growth, the number of distinct terms as well as the total number of terms are tracked for each document and summed as the index is built. In general, the measured vocabulary approaches Heaps' law more as it increases, indicating that residuals of the earlier points on the graph are due to lack of documents searched.

![alt text](image.png)

Fitted parameters:
    K = 4.206
    b = 0.625

The b value found is just above the typical range for English. From the other evidence, this number is likely caused by the small set of documents, as many unqiue words are found initially but the corpus does not have enough to push the b value into the normal range.

## Q2. Parameter tuning

### Q2.a How sensitive are BM25 (k1, b) and query likelihood (μ) to their parameters on the train topics?

For BM25, the k1 values are much less sensitive than the b values, which range up to 0.3 in a single incremend of 0.25. Based on the data, the highest nDCG@10 values come from a b value of 0.75 and a k1 value of 1.6. The nDCG@10 value consistently increases as k1 increases, so higher values for k1 may lead to better results. The best result appeared at b = 0.75 and k1 = 1.6.
![alt text](image-1.png)

Default:
    Train: 0.453
    Test:  0.406
Tuned:
    Train: 0.458
    Test:  0.408

For QL, the average nDCG@10 values decreased as mu values increased. In the range 1000 <= mu >= 3000, the highest nDCG@10 value appears at mu = 1000, which is the best setting.
![alt text](image-2.png)

Default:
    Train: 0.698
    Test:  0.748
Tuned:
    Train: 0.745
    Test:  0.729

### Q2.b How much of the gain from tuning survives on the test topics, and why?

BM25:
For the test and train datasets, both the default and tuned models fell by about the same amount. This still left the tuned model higher, although the gap closed significantly. Based on the other values around the tuned value, it is not a particularly sharp optimum, as it is only slightly ahead of other parameters.

QL:
Between both models, tuned fell with the test set while the default value rose significantly. With the train set, the tuned model represents a high peak as the graph appears to slowly approach 0 as the value of mu increases.

## Q3. Model comparison

### Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?

![alt text](image-3.png)

### Q3.b Which differences are statistically significant, and how many queries account for each average difference?

Most most significant differences are with ql_2000, which performs much better on each metric than the other two models. Each model uses all 55 queries.

## Q4. Pool bias

### Q4.a What fraction of each model's top 10 was ever judged?

![alt text](image-4.png)

### Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?

![alt text](image-5.png)
![alt text](image-7.png)

## Q5. Failure analysis

### Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?

![alt text](image-6.png)

### Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?

[placeholder]
