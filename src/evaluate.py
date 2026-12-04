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

# TF - IDF


# BM25


# Query Likelihood