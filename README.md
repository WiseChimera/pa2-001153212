# PA2 - A Search Engine for the KSU Web
## 0. Overview
This project tasks us with building a search engine over a fixed crawl of the Kennesaw State University web: an inverted indexer, three ranking models, an interactive search interface, and an evaluation harness that scores each model against a set of queries with relevance judgments.

## 1. Run Instructions
Each of the main three files is run seperately, and uses a different run statement.

### 1.1. Indexer
The indexer is run with a simple run command using the name of the file, indexer.py.
It requires no parameters, and when it is run it preprocesses and creates an inverted index for the given KSU webpages corpus. The result is stored in index.json, where all terms are sorted alphabetically. The file is run with the line 'python indexer.py'

### 1.2. Search
The search file contains each of the ranking models: TF-IDF, BM25, and Query Likelihood. The run statement includes the model as the first parameter with the '--model' tag followed by any model specific parameters. The last parameter in all models is the run type, designated by '--type', which selects either an interactive run where a user query is inputted or a batch run which runs every predetermined query. 
For example, 'python search.py --model bm25 --k1 1.2 --b 0.75 --type batch

If the batch type is selected, then the chosen model will be run over all pregenerated topics, however if the interactive mode is selected, it will accept a user query and rank documents which best answer the precieved information need.

The search file runs based on the index created by indexer.py, and as such must be run after the indexer file. It also utilizes the list of given queries and ranks all documents within the corpus using each search model.

The TF-IDF model is run with only the model and type as parameters. It is run through the command: 'python search.py --model tf-idf --type (type)' where type can be interative or batch.

BM25 is run with k1 and b values as parameters, which are both non-negative float values. It is run with 'python search.py --model bm25 --k1 (k1) --b (b) --type (type)', where k1 and b must follow the given restrictions, and type retains the same two values.

Query Likelihood is run with the parameter mu, which is a non-negative integer value. For example, 'python search.py --model ql --mu (mu) --type (type)'.

Once the search file is run, it stores the result as a run file under the 'runs/' folder. For a batch search, a tag corresponding to the model and model parameters used seperated by underscores, such as 'bm25_1.2_0.75', is given as the name of the run file. Interactive searches are saved as 'user_query_#', wher '#' represents a number starting at 1. Each user query is saved on a seperate file. If user query run files are deleted, the new run will fill in the first empty slot found.

### 1.3. Evaluate
The evaluate file runs over a given run file, evaluating each topic within that file across 5 metrics: Precision at 10, Mean Average Precision at 100, normative Discounted Cumulative Gain, Mean Recipricol Rank, and Judged at 10. These metrics are each calculated per query as well as averaged across all queries in a run file. 

Since the evaluate stage uses the precreated queries with human judgement rankings as a comparison, the program is not able to evaluate interactive user queries.

The file is run with both a run tag as well as a query set. The tags are accepted in the same format as they are written in "runs/", and only existing run files can be evaluated. The query datasets are split between 'train' and 'test', and these are the options for the qrels parameter. For example 'python evaluate.py --run bm25_1.2_0.75 --qrels train'.

## 2. Group Members
Name: Darren Ni - netid: dni1 - WiseChimera


Name: Evan Horn - netid: ehorn6 - EvanH0214


## 3. Contributions
Darren Ni - BM25, metrics calculations, P@10, MAP, nDCG@10, Q3, Q4, Q5

Evan Horn - Corpus document preprocessing, Inverted index construction, TF-IDF, Query-Likelihood, MRR, Judged@10, Q1, Q2

## 4. Preprocessing decisions
text of each document tokenized
all alphabetic characters converted to lower case
nltk stopword list used to remove boilerplate
re used to remove tokens starting with non alphanumeric characters
remaining tokens lemmatized

## 5. TF_IDF
The tf-idf model chosen is lnc.ltc

## 6. BM25
In order to deal with negative IDF values for common terms, a value of 1 was added within the log. This is to prevent an error of BM25 assigning a value of 0 for multiple topics.
