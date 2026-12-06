# PA2 - A Search Engine for the KSU Web
## 0. Overview
This project tasks us with building a search engine over a fixed crawl of the Kennesaw State University web: an inverted indexer, three ranking models, an interactive search interface, and an evaluation harness that scores each model against a set of queries with relevance judgments.

## 1. Group Members
Name: Darren Ni - netid: 001153212 - WiseChimera


Name: Evan Horn - netid: 001146759 - EvanH0214


## 2. Contributions
Darren Ni - BM25, metrics calculations

Evan Horn - Corpus document preprocessing, Inverted index construction, TF-IDF, Query-Likelihood

## 3. Instructions



## 4. Preprocessing decisions
text of each document tokenized
all alphabetic characters converted to lower case
nltk stopword list used to remove boilerplate
re used to remove tokens starting with non alphanumeric characters
remaining tokens lemmatized

## 5. TF_IDF
The tf-idf model chosen is lnc.ltc
