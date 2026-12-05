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

# Fetcbh queries
def fetch_queries():
    queries = []
    with query_path.open("r", encoding="utf-8") as query_file:
        for line in query_file:
            query = json.loads(line)
            queries.append(query)
    return queries

queries = fetch_queries()

# TF - IDF - lnc.ltc


# BM25


# Query Likelihood