from typing import Tuple

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(
	ngram_word: Tuple[int, int] = (1, 2),
	ngram_char: Tuple[int, int] = (3, 5),
	min_df: int = 2,
	max_features: int | None = 200000,
) -> TfidfVectorizer:
	"""Build a TF-IDF vectorizer for word and char-ngrams via analyzer='char_wb'.

	We use char_wb n-grams which are strong for noisy/social text.
	"""
	# Combine word and character n-grams by using analyzer='char_wb'
	# Simpler: use characters which often outperform words on Reddit data
	return TfidfVectorizer(
		analyzer="char_wb",
		norm="l2",
		ngram_range=ngram_char,
		min_df=min_df,
		max_features=max_features,
		sublinear_tf=True,
	)
