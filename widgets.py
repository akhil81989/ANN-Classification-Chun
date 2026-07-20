import gensim
from gensim.models import Word2Vec, keyedvectors

import gensim.downloader as api

wv = api.load('word2vec-google-news-300')
# vec_king = wv.similarity('hockey', 'sports')
# for each in vec_king:
#     print(each)

print(wv.similarity('hockey', 'sports'))
print(wv.similarity('asdf', 'asdf'))
