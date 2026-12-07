from pathlib import Path
import json
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
nltk.download('stopwords')
nltk.download('punkt')
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
from nltk import pos_tag
nltk.download('averaged_perceptron_tagger_eng')
import re
import time

# Preprocess corpus and build inverted index


# --Preprocessing--

# Path to access corpus
index_path = Path(__file__).parent.parent/"data"/"index.json"
index_path.parent.mkdir(parents=True, exist_ok=True)

corpus_path = Path(__file__).parent.parent/"data"/"corpus.jsonl"
corpus_path.parent.mkdir(parents=True, exist_ok=True)

stats_path = Path(__file__).parent.parent/"artifacts"/"index_stats.json"
stats_path.parent.mkdir(parents=True, exist_ok=True)

heaps_path = Path(__file__).parent.parent/"data"/"heaps.jsonl"
heaps_path.parent.mkdir(parents=True, exist_ok=True)

# Clear files from previous builds
index_path.write_text("", encoding="utf-8")
stats_path.write_text("", encoding="utf-8")
heaps_path.write_text("", encoding="utf-8")

# Dump index to json file
def dump_index(postings_list):
    with index_path.open("w", encoding="utf-8") as index_file:
        for term, postings in sorted(postings_list.items()):
            line = json.dumps({term: postings}, ensure_ascii=False)
            index_file.write(line + "\n")

# Dump index statistics to json file
def dump_stats(num_docs, num_terms, num_postings, total_tokens, avgdl, index_bytes_on_disk, build_seconds, preprocessing_configuration):
    with stats_path.open("w", encoding="utf-8") as stats_file:
        record = {"num_docs": num_docs, "num_terms": num_terms, "num_postings": num_postings, "total_tokens": total_tokens, "avgdl": avgdl, "size_on_disk": index_bytes_on_disk, "build_seconds": build_seconds, "preprocessing_configuration": preprocessing_configuration}
        json.dump(record, stats_file, ensure_ascii=False, indent=4)

# Dump heaps file
def dump_heaps(heaps_points):
    with heaps_path.open("w", encoding="utf-8") as heaps_file:
        for i, (doc_id, values) in enumerate(heaps_points.items()):
            point = [i, [doc_id, values]]
            heaps_file.write(json.dumps(point) + "\n")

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
    patterns = [r'^[a-zA-Z0-9]+$', r'^[a-zA-Z0-9]+-[a-zA-Z0-9]+$', r'^[a-zA-Z0-9]+-[a-zA-Z0-9]+-[a-zA-Z0-9]+$', r'^\d{1,2}/\d{1,2}/\d{2,4}$', r'^\d{3}-\d{3}-\d{4}$'] 
    # Match patterns 
    filtered_tokens = [token for token in filtered_tokens if any(re.match(pattern, token) for pattern in patterns)]
    # Remove purely numeric tokens
    filtered_tokens = [token for token in filtered_tokens if (not token.isdigit() or len(token) == 4 and 1900 <= int(token) <= 2099)]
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


# --Inverted Index--

# Term dictionary - non-boilerplate
def create_term_dictionary(tokens):
    term_dict = {}
    for token in tokens:
        if token not in term_dict:
            term_dict[token] = len(term_dict) + 1  # Assign a unique ID starting from 1
    return term_dict

# Postings list - (doc_id, tf, [positions])
postings_list = {}
def add_to_postings_list(tokens, doc_id):
    unique = 0
    total = 0
    for position, token in enumerate(tokens):
        if token not in postings_list:
            postings_list[token] = []
            unique += 1
        # Check if the token already has an entry for this doc_id
        existing_entry = next((entry for entry in postings_list[token] if entry[0] == doc_id), None)
        if existing_entry:
            existing_entry[1] += 1  # Increment term frequency
            existing_entry[2].append(position)  # Append position
        else:
            postings_list[token].append([doc_id, 1, [position]])  # New entry: [doc_id, tf, [positions]]
        total += 1
    return unique, total

# Open corpus file and process each document

start_time = time.perf_counter()
num_tokens = 0
num_docs = 0
unique_terms = 0
total_terms = 0
heaps_points = {}
with corpus_path.open("r", encoding="utf-8") as corpus_file:
    for line in(corpus_file):
        doc = json.loads(line)
        doc_id = doc["doc_id"]
        text = doc.get("text", "")
        tokens = tokenize_text(text)
        num_tokens += len(tokens)
        filtered_tokens = remove_boilerplate(tokens)
        lemmatized_tokens = lemmatize_tokens(filtered_tokens)
        term_dict = create_term_dictionary(lemmatized_tokens)
        unique, total = add_to_postings_list(lemmatized_tokens, doc_id)
        unique_terms += unique
        total_terms += total
        num_docs += 1
        heaps_points[doc_id] = [unique_terms, total_terms]
        print(f"Processed document ID: {doc_id}")

elapsed = time.perf_counter() - start_time
print(f"Indexing finished in {elapsed:.1f} seconds")

print("Dumping index to json file")
dump_index(postings_list)

# --Index statistics--

# num_docs
num_docs = num_docs

# number of terms
num_terms = 0
for postings in postings_list.values():
    num_terms += 1

# num_postings
num_postings = sum(len(postings) for postings in postings_list.values())

# total_tokens
total_tokens = num_tokens

# avgdl
avgdl = total_tokens / num_docs 

# size_on_disk
size_on_disk = index_path.stat().st_size

# build_time
build_time = elapsed

# preprocessing_configuration
preprocessing_configuration = "stopwords removal, lowercase, enforce alphanumeric start, lemmatization"

print("Dumping index statistics to json file")
dump_stats(num_docs, num_terms, num_postings, total_tokens, avgdl, size_on_disk, build_time, preprocessing_configuration)

print("Dumping heaps file")
dump_heaps(heaps_points)
