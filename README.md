# PA2 - A Search Engine for the KSU Web
## 0. Overview
This project tasks us with building a search engine over a fixed crawl of the Kennesaw State University web: an inverted indexer, three ranking models, an interactive search interface, and an evaluation harness that scores each model against a set of queries with relevance judgments.

## 1. Group Members
Name: Darren Ni - netid: 001153212 - WiseChimera


Name: Evan Horn - netid: 001146759 - EvanH0214


## 2. Contributions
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
