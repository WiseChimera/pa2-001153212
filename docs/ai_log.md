## AI log

Evan:

Use:
debugging tf-idf 

Error:
json.decoder.JSONDecodeError: Extra data: line 2 column 1 (char 3981)

Solution:
Alter how program accesses the inverted index by preloading it instead of accessing for each term in a loop