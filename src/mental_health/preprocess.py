import re
from typing import Iterable

import regex as reg
import emoji

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
USER_RE = re.compile(r"(?:u/|@)\w+", re.IGNORECASE)
SUB_RE = re.compile(r"r/\w+", re.IGNORECASE)
MULTISPACE_RE = re.compile(r"\s+")


def basic_clean(text: str) -> str:
	if not isinstance(text, str):
		return ""
	x = text
	# Normalize emoji to text aliases
	x = emoji.replace_emoji(x, replace=" ")
	# URLs, mentions, subs
	x = URL_RE.sub(" ", x)
	x = USER_RE.sub(" ", x)
	x = SUB_RE.sub(" ", x)
	# Remove control chars
	x = reg.sub(r"\p{C}+", " ", x)
	# Keep basic punctuation, remove other symbols
	x = reg.sub(r"[^\p{L}\p{N}\p{Zs}\.,;:!\?\-']+", " ", x)
	# Lowercase
	x = x.lower()
	# Collapse spaces
	x = MULTISPACE_RE.sub(" ", x).strip()
	return x


def clean_corpus(texts: Iterable[str]) -> list[str]:
	return [basic_clean(t) for t in texts]
