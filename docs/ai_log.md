## AI log

Evan:

Use:
debugging tf-idf 

Error:
json.decoder.JSONDecodeError: Extra data: line 2 column 1 (char 3981)

Solution:
Alter how program accesses the inverted index by preloading it instead of accessing for each term in a loop

Use:
Optimizing indexer to remove irrelevant numeric tokens while keeping dates

Error:
Purely numeric tokens make up over 3000 terms in postings list, and many are not useful

Solution:
filtered_tokens = [token for token in filtered_tokens if (not token.isdigit() or len(token) == 4 and 1900 <= int(token) <= 2099)]