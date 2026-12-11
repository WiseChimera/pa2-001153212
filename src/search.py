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
import argparse
import time

DEFAULT_TITLE_BOOST = 0.5

# Paths to access data
topics_path = Path(__file__).parent.parent/"data"/"topics.jsonl"
topics_path.parent.mkdir(parents=True, exist_ok=True)

index_path = Path(__file__).parent.parent/"data"/"index.json"
index_path.parent.mkdir(parents=True, exist_ok=True)

stats_path = Path(__file__).parent.parent/"artifacts"/"index_stats.json"
stats_path.parent.mkdir(parents=True, exist_ok=True)

query_path = Path(__file__).parent.parent/"data"/"queries.json"
query_path.parent.mkdir(parents=True, exist_ok=True)

corpus_path = Path(__file__).parent.parent/"data"/"corpus.jsonl"
corpus_path.parent.mkdir(parents=True, exist_ok=True)

# Dump queries to JSON file
def dump_queries(queries):
    with query_path.open("w", encoding="utf-8") as query_file:
        for query in queries:
            line = json.dumps(query, ensure_ascii=False)
            query_file.write(line + "\n")

# Dump run into run file
def dump_scores(query_id, ranked_results, tag, run_path):
    rank = 1
    for doc_id, score in ranked_results:
        with run_path.open("a", encoding="utf-8") as run_file:
            run_file.write(f"{query_id} Q0 {doc_id} {rank} {score} {tag}\n")
        rank += 1

# Dump user queries into run file
def dump_user_scores(ranked_results_with_metadata, query_terms, run_path):
    rank = 1
    for doc_id, score, title, URL in ranked_results_with_metadata:
        with run_path.open("a", encoding="utf-8") as run_file:
            run_file.write(f"{rank} {doc_id} {score} {title} {URL} {query_terms}\n")
        rank += 1

# Look up corpus to match doc_id with title and URL
def load_document_metadata():
    metadata = {}
    with corpus_path.open("r", encoding="utf-8") as corpus_file:
        for line in corpus_file:
            doc = json.loads(line)

            metadata[doc["doc_id"]] = {
                "title": doc["title"],
                "url": doc["url"]
            }

    return metadata
        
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

# Process query
def process_user_query(query):
    query_tokens = tokenize_text(query)
    filtered_query_tokens = remove_boilerplate(query_tokens)
    lemmatized_query_tokens = lemmatize_tokens(filtered_query_tokens)
    return lemmatized_query_tokens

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

def load_stats():
    with stats_path.open("r", encoding="utf-8") as stats_file:
        record = json.load(stats_file)
        num_docs = (record["num_docs"])
        num_terms = (record["num_terms"])
        num_postings = (record["num_postings"])
        total_tokens = (record["total_tokens"])
        avgdl = (record["avgdl"])

    return num_docs, num_terms, num_postings, total_tokens, avgdl
print("Loading inverted index")
postings_list = load_index()
print(f"Loaded {len(postings_list)} terms.")

print("Loading queries")
queries = fetch_queries()
print(f"Loaded {len(queries)} queries.")

print("Loading stats")
num_docs, num_terms, num_postings, total_tokens, avgdl = load_stats()
print(f"Loaded stats")

# TF - IDF -- lnc.ltc
def tf_idf(query_tokens):

    # Document side

    # comput document vectors
    doc_vectors = {}
    for term, postings in postings_list.items():
        for doc_id, tf, positions in postings:
            if doc_id not in doc_vectors:
                doc_vectors[doc_id] = {}
            doc_vectors[doc_id][term] = 1 + math.log10(tf)

    # normalize
    for doc_id in doc_vectors:
        norm = math.sqrt(
            sum(weight ** 2 for weight in doc_vectors[doc_id].values()))
        if norm > 0:
            for term in doc_vectors[doc_id]:
                doc_vectors[doc_id][term] /= norm

    # Query side 

    # tf and df weights
    query_tf = Counter(query_tokens)
    query_weights = {}
    for term, tf_q in query_tf.items():
        if term not in postings_list:
            continue
        df = len(postings_list[term])
        idf = math.log10(num_docs / df)
        query_weights[term] = ((1 + math.log10(tf_q)) * idf)

    # Normalize
    norm = math.sqrt(sum(weight**2 for weight in query_weights.values()))
    if norm > 0:
        for term in query_weights:
            query_weights[term] /= norm

    candidate_docs = set()
    for term in query_weights:
        if term in postings_list:
            for doc_id, tf, positions in postings_list[term]:
                candidate_docs.add(doc_id)
    
    # comparison / ranking
    scores = {}
    for doc_id in candidate_docs:
        score = 0
        for term in query_weights:
            q_weight = query_weights[term]
            d_weight = doc_vectors[doc_id].get(term, 0)
            score += q_weight * d_weight

        scores[doc_id] = score

    return scores

# BM25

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

def bm25(query_tokens, k1, b):
    scores = {}

    # Count query term frequencies
    query_tf = Counter(query_tokens)

    # loops through query terms
    for term, qtf in query_tf.items():
        # skips terms not in df
        if term not in df:
            continue
        # Calculate IDF
        idf = math.log(1 + (N_bm25 - df[term] + 0.5) / (df[term] + 0.5))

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

# Query Likelihood
def ql(query_tokens, mu):
    # Query term frequency (qtf)
    qtf = Counter(query_tokens)

    # Document term frequency (tf)
    doc_tf = {}
    for term, postings in postings_list.items():
        doc_tf[term] = {}
        for doc_id, tf, positions in postings:
            doc_tf[term][doc_id] = tf

    # Collection probability (P(t | C))
    collection_probabilities = {}
    C = total_tokens
    for term in query_tokens:
        if term not in doc_tf:
            continue
        cf = sum(doc_tf[term].values())
        collection_probabilities[term] = cf / C

    # Document length
    doc_lengths = {}
    for term, postings in postings_list.items():
        for doc_id, tf, positions in postings:
            if doc_id not in doc_lengths:
                doc_lengths[doc_id] = 0
            doc_lengths[doc_id] += tf

    # Scores
    candidate_docs = set()
    for term in query_tokens:
        if term in postings_list:
            for doc_id, tf, positions in postings_list[term]:
                candidate_docs.add(doc_id)

    scores = {}
    for doc_id in candidate_docs:
        score = 0
        doc_len = doc_lengths[doc_id]
        for term, qtf_term in qtf.items():
            tf_td = doc_tf.get(term, {}).get(doc_id, 0)
            p_tc = collection_probabilities.get(term, 0)
            prob = (tf_td + mu * p_tc) / (doc_len + mu)
            if prob > 0:
                score += qtf_term * math.log(prob)
        scores[doc_id] = score

    return scores

def load_title_tokens():
    title_tokens = {}
    with corpus_path.open("r", encoding="utf-8") as corpus_file:
        for line in corpus_file:
            if not line.strip():
                continue
            doc = json.loads(line)
            title = doc.get("title", "")
            title_tokens[doc["doc_id"]] = Counter(process_user_query(title))
    return title_tokens


def apply_title_boost(scores, query_tokens, title_tokens_map, boost):
    if boost <= 0.0:
        return scores
    q_counts = Counter(query_tokens)
    for doc_id in list(scores.keys()):
        doc_title_counts = title_tokens_map.get(doc_id)
        if not doc_title_counts:
            continue
        bonus = 0.0
        for term, qtf in q_counts.items():
            hits = doc_title_counts.get(term, 0)
            if hits > 0:
                bonus += boost * qtf * (1.0 + math.log1p(hits))
        scores[doc_id] += bonus
    return scores

# Running rankers

# Select model w/ parameters if applicable
# Handle commandline or console input
# Reject incorrect parameters

# Create a parser using argparse
parser = argparse.ArgumentParser(description="Ranking model")
parser.add_argument("--model", type=str, help="Ranking Model")
parser.add_argument("--k1", type=float, help="k1 value")
parser.add_argument("--b", type=float, help="b value")
parser.add_argument("--mu", type=int, help="mu value")
parser.add_argument("--type", type=str, help="Interactive or batch")
parser.add_argument("--title-boost", type=float, help="Title boost weight (0 to disable)")
parser.add_argument("--no-title-boost", action="store_true", help="Disable title boosting without prompting")
parser.add_argument("--use-title-boost", action="store_true", help="Enable title boosting")
args = parser.parse_args()

# Q5- title boost
if args.no_title_boost:
    args.title_boost = 0.0
elif args.title_boost is None:
    if args.use_title_boost:
        args.title_boost = DEFAULT_TITLE_BOOST
    else:
        while True:
            choice = input("Enable title boost? (y/n): ").strip().lower()
            if choice in ("n", "no"):
                args.title_boost = 0.0
                break
            if choice in ("y", "yes"):
                raw = input(f"Title boost weight [default {DEFAULT_TITLE_BOOST}]: ").strip()
                if raw == "":
                    args.title_boost = DEFAULT_TITLE_BOOST
                    break
                try:
                    val = float(raw)
                    if val < 0:
                        print("Weight must be >= 0")
                        continue
                    args.title_boost = val
                    break
                except ValueError:
                    print("Invalid input")
            print("Invalid input")
tb_suffix = f"_tb{args.title_boost}" if args.title_boost > 0 else ""
title_tokens_map = load_title_tokens() if args.title_boost > 0 else {}

# Collect user input for model and parameters if not provided in command line
if not args.model:
    while(True):
        try:
            args.model = input("Enter ranking model (tf-idf, bm25, ql): ")
            if not ((args.model == "tf-idf") or (args.model == "bm25") or (args.model == "ql")):
                print("Invalid model")
                continue
            else:
                break
        except ValueError:
            print("Invalud input")

if args.model == "tf-idf":
    # Create run path for single run
    run_path = Path(__file__).parent.parent/"runs"/f"{args.model}{tb_suffix}"
    run_path.parent.mkdir(parents=True, exist_ok=True)    

elif args.model == "bm25":
    if args.k1 is None:
        while True:
            try:
                args.k1 = float(input("Enter k1 value (ex 1.2): "))
                break
            except ValueError:
                print("Invalid input")

    if args.b is None:
        while True:
            try:
                args.b = float(input("Enter b value (ex 0.75): "))
                break
            except ValueError:
                print("Invalid input")

    # Create run path for single run
    run_path = Path(__file__).parent.parent/"runs"/f"{args.model}_{args.k1}_{args.b}{tb_suffix}"
    run_path.parent.mkdir(parents=True, exist_ok=True)                

elif args.model == "ql":
    if args.mu is None:
        while True:
            try:
                args.mu = int(input("Enter mu value (ex: 2000): "))
                break
            except ValueError:
                print("Invalid input")

    # Create run path for single run
    run_path = Path(__file__).parent.parent/"runs"/f"{args.model}_{args.mu}{tb_suffix}"
    run_path.parent.mkdir(parents=True, exist_ok=True)            

# Check if run type is included
if not args.type:
    while(True):
        try:
            args.type = input("Enter run type (Interactive or Batch): ").lower()
            if not ((args.type == "interactive") or (args.type == "batch")):
                print("Invalid model")
                continue
            else:
                break
        except ValueError:
            print("Invalid input")

# Batch
# Run model on all queries
# Format each 
if args.type == "batch":

    # Clear existing run with this exact tag
    run_path.write_text("", encoding="utf-8")

    if args.model == "tf-idf":
        tag = f"{args.model}{tb_suffix}"
        for query in queries: 
            query_id, query_tokens = query
            scores = tf_idf(query_tokens)
            scores = apply_title_boost(scores, query_tokens, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            dump_scores(query_id, ranked_results[:100], tag, run_path)

    elif args.model == "bm25":
        tag = f"{args.model}_{args.k1}_{args.b}{tb_suffix}"
        for query in queries: 
            query_id, query_tokens = query
            scores = bm25(query_tokens, args.k1, args.b)
            scores = apply_title_boost(scores, query_tokens, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            dump_scores(query_id, ranked_results[:100], tag, run_path)

    elif args.model == "ql":
        tag = f"{args.model}_{args.mu}{tb_suffix}"
        for query in queries: 
            query_id, query_tokens = query
            scores = ql(query_tokens, args.mu)
            scores = apply_title_boost(scores, query_tokens, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            dump_scores(query_id, ranked_results[:100], tag, run_path)

    print("run complete")

# Interactive selection
# Pick one query at a time until user chooses to stop
if args.type == "interactive":
    # Load document metadata to match doc_id with title and URL
    metadata = load_document_metadata()

    while True:

        # Create run path for single run
        user_run_count = 1
        while True:
            run_path = Path(__file__).parent.parent/"runs"/"user_query_{}".format(user_run_count)
            if run_path.is_file():
                user_run_count += 1
            else:
                break

        run_path = Path(__file__).parent.parent/"runs"/"user_query_{}".format(user_run_count)
        run_path.parent.mkdir(parents=True, exist_ok=True)  


        query = input("Enter a query (ex main campus location) or stop to end: ").lower()

        if query == "stop":
            print("run complete")
            break

        # Preprocess user query
        query_terms = process_user_query(query)
        
        if args.model == "tf-idf":
            scores = tf_idf(query_terms)
            scores = apply_title_boost(scores, query_terms, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                        
        if args.model == "bm25":
            scores = bm25(query_terms, args.k1, args.b)
            scores = apply_title_boost(scores, query_terms, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        if args.model == "ql":
            scores = ql(query_terms, args.mu)
            scores = apply_title_boost(scores, query_terms, title_tokens_map, args.title_boost)
            ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        ranked_results_with_metadata = []

        for doc_id, score in ranked_results[:100]:
            title = metadata.get(doc_id, {}).get("title", "")
            url = metadata.get(doc_id, {}).get("url", "")

            ranked_results_with_metadata.append((doc_id, score, title, url))

        dump_user_scores(ranked_results_with_metadata, query_terms, run_path)

        time.sleep(1)