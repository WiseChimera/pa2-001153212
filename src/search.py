import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
nltk.download('stopwords')
import re
nltk.download('punkt')
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
from nltk import pos_tag
nltk.download('averaged_perceptron_tagger_eng')
import json
from pathlib import Path
import math
from collections import Counter

# Path for query
topics_path = Path(__file__).parent.parent/"data"/"topics.jsonl"
topics_path.parent.mkdir(parents=True, exist_ok=True)

index_path = Path(__file__).parent.parent/"data"/"index.json"
index_path.parent.mkdir(parents=True, exist_ok=True)

stats_path = Path(__file__).parent.parent/"artifacts"/"index_stats.json"
stats_path.parent.mkdir(parents=True, exist_ok=True)

query_path = Path(__file__).parent.parent/"data"/"queries.json"
query_path.parent.mkdir(parents=True, exist_ok=True)

# Dump queries to JSON file
def dump_queries(queries):
    with query_path.open("w", encoding="utf-8") as query_file:
        for query in queries:
            line = json.dumps(query, ensure_ascii=False)
            query_file.write(line + "\n")


# Query preprocessing

# Identify stopwords - list adjustable as needed
stop_words = set(stopwords.words('english'))

# Tokenize text 
def tokenize_text(text):
    tokens = word_tokenize(text.lower())
    return tokens

# Boilerplate removal
def remove_boilerplate(tokens):
    # Remove stopwords and punctuation
    filtered_tokens = [token for token in tokens if token not in stop_words]
    # Remove non-alphanumeric tokens and tokens with special characters
    patterns = [r'^[a-zA-Z0-9]+$', r'^[a-zA-Z0-9]+-[a-zA-Z0-9]+$', r'^[a-zA-Z0-9]+-[a-zA-Z0-9]+-[a-zA-Z0-9]+$']  
    filtered_tokens = [token for token in filtered_tokens if any(re.match(pattern, token) for pattern in patterns)]
    return filtered_tokens

# lemmetization
# Helper to map POS tags to WordNet format
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return 'a' # adjective
    elif tag.startswith('V'):
        return 'v' # verb
    elif tag.startswith('N'):
        return 'n' # noun
    elif tag.startswith('R'):
        return 'r' # adverb
    else:
        return 'n'

def lemmatize_tokens(tokens):
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = []

    for token in tokens:
        pos = pos_tag([token])[0][1]
        wordnet_pos = get_wordnet_pos(pos)
        lemmatized_token = lemmatizer.lemmatize(token, pos=wordnet_pos)
        lemmatized_tokens.append(lemmatized_token)

    return lemmatized_tokens

# Fetch queries and preprocess
def query_preprocessing():
    queries = []
    with topics_path.open("r", encoding="utf-8") as topics_file:
        for line in topics_file:
            topic = json.loads(line)
            query_id = topic.get("qid", "")
            query_text = topic.get("query", "")
            query_tokens = tokenize_text(query_text)
            filtered_query_tokens = remove_boilerplate(query_tokens)
            lemmatized_query_tokens = lemmatize_tokens(filtered_query_tokens)
            queries.append((query_id, lemmatized_query_tokens))
    print("Dumping queries to json file")
    dump_queries(queries)

# Fetch queries
def fetch_queries():
    queries = []
    with query_path.open("r", encoding="utf-8") as query_file:
        for line in query_file:
            query = json.loads(line)
            queries.append(query)
    return queries

queries = fetch_queries()

# Loads inverted index
def load_index():
    postings_list = {}
    with index_path.open("r", encoding="utf-8") as index_file:
        for line in index_file:
            entry = json.loads(line)
            term = next(iter(entry))
            postings = entry[term]
            postings_list[term] = postings
    return postings_list

print("Loading inverted index")
postings_list = load_index()
print(f"Loaded {len(postings_list)} terms.")

# TF - IDF -- lnc.ltc



# calculates doc length, df, N, avgdl for bm25
doc_lengths = {}
for term, postings in postings_list.items():
    for doc_id, tf, positions in postings:
        if doc_id not in doc_lengths:
            doc_lengths[doc_id] = 0
        doc_lengths[doc_id] += tf

df = {}
for term, postings in postings_list.items():
    df[term] = len(postings)

N_bm25 = len(doc_lengths)
avgdl = sum(doc_lengths.values()) /N_bm25

# BM25
def bm25(query_tokens, k1=1.2, b=0.75):
    scores = {}

    # Count query term frequencies
    query_tf = Counter(query_tokens)

    # loops through query terms
    for term, qtf in query_tf.items():
        # skips terms not in df
        if term not in df:
            continue
        # Calculate IDF
        idf = math.log((N_bm25 - df[term] + 0.5) / (df[term] + 0.5))

        # Retrieve postings for the term
        postings = postings_list.get(term, [])

        # calculates the last bm25 terms for tf normalization
        for doc_id, tf, positions in postings:
            doc_length = doc_lengths[doc_id]
            bm25_numerator = (k1 + 1) * tf
            bm25_denominator = k1 * (1 - b + b * (doc_length / avgdl)) + tf

            term_score = qtf * idf * (bm25_numerator / bm25_denominator)

            if doc_id not in scores:
                scores[doc_id] = 0

            # Add term score to document score
            scores[doc_id] += term_score
    return scores

# Test BM25 
query_id, query_tokens = queries[0]

scores = bm25(query_tokens)

# Sort documents by descending bm25 score for top 5
ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

print(f"\nQuery ID: {query_id}")
print(f"Query tokens: {query_tokens}")
print("\nTop 5 BM25 results:")

for doc_id, score in ranked_results[:5]:
    print(f"Document: {doc_id} | BM25 Score: {score:.4f}")

# Query Likelihood