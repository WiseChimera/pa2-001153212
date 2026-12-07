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

BM25:
In order to find the optimal values for k1 and b for BM25, a range of values were tested with k1 values between 0.8 and 1.6 incremented by 0.2, and b values between 0.25 and 1.25 incremented by 0.25. All combinations of these values were tested, with the best model having a k1 of 1.6 and b of 0.75. Although these parameters give the highest nDCG@10 value, it is not particularly high compared to other values tested, indicating a broader plateau of values. Along with this, values appear to increase as k1 increases, meaning that a more optimal value may exist beyond the range of values tested.
![alt text](image-1.png)

Default: (k1: 1.2, b: 0.75)
    Train: 0.453
    Test:  0.406
Tuned: (k1: 1.6, b: 0.75)
    Train: 0.458
    Test:  0.408

QL:
Different mu values had a much more promient effect on nDCG@10 for Query Likelihood. Mu values between 1000 and 3000 were tested with increments of 500, and the most optimal value found was mu of 1000. The optimum at this point indicates a sharp peak in the train optimum, where values strictly decrease as mu values increase.

![alt text](image-2.png)

Default:
    Train: 0.698
    Test:  0.748
Tuned:
    Train: 0.745
    Test:  0.729

### Q2.b How much of the gain from tuning survives on the test topics, and why?

BM25:
For the test dataset, both the default and tuned  models decreased by about the same amount. This indicates that the model generally performed worse on the test set than on the train set. Although the tuned model still performs slightly better than the default parameters, the gap in nDCG@10 scores closed slightly between datasets.

QL:
Between both models, tuned fell with the test set while the default value rose significantly. This difference indicates that the tuned value for mu was overfitted to the train data, as it did not maintain effectiveness when switching to the test set.

## Q3. Model comparison

### Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?

Using the tuned parameters found in Q2, each model is plotted for each of the four metrics. TF-IDF used the lnc.ltc model, BM25 used a k1 value of 1.6 and b of 0.75, and QL used a mu value of 1000. Across every metric, QL performs better than TF-IDF and BM25, while TF-IDF is in second place.
![alt text](image-8.png)

### Q3.b Which differences are statistically significant, and how many queries account for each average difference?

![alt text](image-9.png)

The most polarized query in the test set in terms of nDCG@10 is query t06, where tf-idf and bm25 have a score of 0, while ql has a score of 1. 

The most similar Scores appear in query t28, where tf-idf scores 0.964 while bm25 and ql got 1.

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
