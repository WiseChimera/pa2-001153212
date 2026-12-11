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
In order to find the optimal values for k1 and b for BM25, a range of values were tested with k1 values between 0.8 and 1.6 incremented by 0.2, and b values between 0.25 and 1.25 incremented by 0.25. All combinations of these values were tested, with the best model having a k1 of 1.4 and b of 0.75. Although these parameters give the highest nDCG@10 value, it is not particularly high compared to other values tested, indicating a broader plateau of values. 

![alt text](image-10.png)

Default: (k1: 1.2, b: 0.75)
    Train: 0.709  |
    Test: 0.750
Tuned: (k1: 1.4, b: 0.75)
    Train: 0.714  |
    Test:  0.750

QL:
Different mu values had a much more promient effect on nDCG@10 for Query Likelihood. Mu values between 500 and 3500 were tested with increments of 500, and the most optimal value found was mu of 500. The optimum at this point indicates a sharp peak in the train optimum, where values rapidly fall as mu increases.

![alt text](image-1.png)

Default:
    Train: 0.698  |
    Test: 0.729
Tuned:
    Train: 0.754  |
    Test: 0.773

### Q2.b How much of the gain from tuning survives on the test topics, and why?

BM25:
On the test dataset, both the default and tuned models took on the same average value for nDCG@10. Although both models performed significantly better on the test set than the train set, all of the gain from the tuned model was lost. 

QL:
Similar to BM25, both the default and tuned models increased their nDCG@10 scores on the test set. Unlike BM25, however, most of the gain from the tuned model on the train set survived the switch to the test set. Despite this, around 20% of the gain was lost in the switch, with the difference shifting from 0.56 to 0.44.

## Q3. Model comparison

### Q3.a How do TF-IDF, BM25, and query likelihood compare on the test topics, on P@10, MAP, nDCG@10, and MRR?

Using the tuned parameters found in Q2, each model is plotted for each of the four metrics. TF-IDF used the lnc.ltc model, BM25 used a k1 value of 1.4 and b of 0.75, and QL used a mu value of 500. The results are shown in the table below

![alt text](image-2.png)

### Q3.b Which differences are statistically significant, and how many queries account for each average difference?

![alt text](image-8.png)

![alt text](image-9.png)

![alt text](image-11.png)

### BM25 vs TF-IDF
At the lower extreme, t43 only has 2 documents in the qrels test file rated as relevant. Both models placed ksu-1322 in first, but TF-IDF ranked the other relevant document, ksu-1320, at second while BM25 ranked it 19th. At the higher extreme, ksu-0010, BM25 ranked all three qrels relevant documents in the top 10, with the most relevant document ranking number 1, while TF-IDF had the first qrels relevant document in 7th while the most relevant is rank 17.

### BM25 vs QL
For BM25 vs QL, the lower extreme was for query t06, which had only one document rated as relevant in qrels. BM25 ranked that document second while QL ranked it first. In the higher extreme, query t40 has 3 seperate documents rated as highly relevant and 2 more rated as somewhat relevant. BM25 ranked all 3 highly relevant documents in the top 10, while QL ranked the first highly relevant document in 14th. BM25 also had the 2 somewhat relevant documents in the top 20, and while QL ranked one of those documents at number 6, the other was at rank 73.

## Q4. Pool bias

### Q4.a What fraction of each model's top 10 was ever judged?

![alt text](image-12.png)

For each of the models, the average amount of the top 10 that were judged in the qrels file was relatively high. Since the judgements were based on a BM25 baseline, it would follow that the BM25 ranking model has a higher portion of its top 10 doucments judged due to the similar rating process, which is shown in the table. On the other hand, the judgements are most unfair to TF-IDF due to its lower portion of top ranked documents that received a relevance score.

### Q4.b What do you find when you judge 10 unjudged pages yourself, and what does that mean for your Q3 conclusions?

For TF-IDF the top 10 unjudged documents are:

![alt text](image-4.png)

When rating each unjudged documents on a scale of 0-2, these are the results:

![alt text](image-5.png)

For queries t02 and t06, none of the top unjudged documents had any relevance to the information need of the query. Because of this, each of them was rated 0. For t10 on the other hand, each of the unjudged documents had some relevance to the information need depicted in the query. Each of them mentioned information related to international students such as orientation dates or graduate certificates available to international students. Despite this, none of them specifically mentioned admissions for international students, so they are all rated as somewhat relevant.

When looking at the conclusions from Q3, the lack of relevant documents found in the top unjudged documents by TF-IDF follow with the relatively poor performance of TF-IDF when compared to BM25


## Q5. Failure analysis

### Q5.a Which test queries fail worst, and why — diagnosed with evidence from your own system, specifically to each query?

The best model across the test topics was the tuned Query Likelihood model with a mu of 500. For this model, the three worst topics by nDCG@10 are t40, t02, and t42.

#### t40:

The first query is given as:

{"qid": "t40", "query": "who is the president of Kennesaw State", "description": "A visitor wants to know who the current university president is."}

Top 5 results:

![alt text](image-6.png)

The top result is a page about the KSU Alumni Association 2026-2027 officers. It mentions important query terms such as 'president' and 'Kennesaw States' many times, explaining why this document was ranked high while not addressing the actualy information need of the query.

#### t02:

The next query is given as:

{"qid": "t02", "query": "on campus housing options", "description": "A prospective student wants to compare the residence halls and living options on campus."}

Top 5 results:

![alt text](image-7.png)

The top result is an update page listing new features of Kennesaw States, with new on-campus housing making up a large portion of the page. Although the page mentions on-campus housing, which is what the query itself says, it does not address the information need presented in the description.

#### t42:

The last query is given as:

{"qid": "t42", "query": "Holocaust museum", "description": "A visitor wants to know about the Museum of History and Holocaust Education."}

Top 5 results:

![alt text](image-13.png)

The top result is a page titled Georgia Journeys: Legacies of World War 2. Although this page appears to contain the information requested by the query, the site is locked behind an account login, and cannot be verified further without a sign in.


### Q5.b Implement one fix. What does it gain on the queries it targets, and what does it cost elsewhere?

The fix implemented was to put a higher emphasis on the title of the page. When the fix is implemented on QL with a mu of 500, the results are the following:

![alt text](image-14.png)

As can be seen, on average, the nDCG@10 of the lowest 3 topics increased after implementing the fix. Despite the gain on topics t02 and t42, topic t40, the lowest performing topic before the fix, actually performed worse after the fix.
