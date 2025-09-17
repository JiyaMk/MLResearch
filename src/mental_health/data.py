import os
import glob
from typing import List, Tuple

import pandas as pd


def _normalize_label(raw: str) -> str:
	if not isinstance(raw, str):
		return ""
	lab = raw.strip().lower()
	# Collapse internal whitespace
	lab = " ".join(lab.split())
	mapping = {
		"drug and alcohol": "Drug and Alcohol",
		"drug & alcohol": "Drug and Alcohol",
		"early life": "Early Life",
		"personality": "Personality",
		"trauma and stress": "Trauma and Stress",
	}
	return mapping.get(lab, lab.title())


def _read_one_csv(path: str) -> pd.DataFrame:
	df = pd.read_csv(path)
	# Attempt to unify text/label columns across different labelled files
	possible_text_cols = [
		"selftext",
		"text",
		"body",
	]
	possible_label_cols = [
		"Label",
		"label",
	]
	text_col = next((c for c in possible_text_cols if c in df.columns), None)
	label_col = next((c for c in possible_label_cols if c in df.columns), None)
	if text_col is None:
		raise ValueError(f"No text column found in {path}. Columns: {list(df.columns)}")
	if label_col is None:
		raise ValueError(f"No label column found in {path}. Columns: {list(df.columns)}")
	out = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
	# Normalize labels
	out["label"] = out["label"].astype(str).map(_normalize_label)
	return out


def load_labelled_dataset(labelled_dir: str) -> pd.DataFrame:
	"""Load all labelled CSVs from a directory into a single DataFrame.

	The loader searches for .csv files and extracts text/label columns.
	"""
	pattern = os.path.join(labelled_dir, "*.csv")
	paths = sorted(glob.glob(pattern))
	if not paths:
		raise FileNotFoundError(f"No CSV files found under {labelled_dir}")
	frames: List[pd.DataFrame] = []
	for p in paths:
		try:
			frames.append(_read_one_csv(p))
		except Exception as e:
			# Skip files that do not conform; log minimal info
			print(f"Skipping {p}: {e}")
	if not frames:
		raise RuntimeError("No valid labelled CSVs found.")
	df = pd.concat(frames, axis=0, ignore_index=True)
	# Drop empty texts and NA labels
	df = df.dropna(subset=["text", "label"]).copy()
	# Normalize whitespace
	df["text"] = df["text"].astype(str)
	return df


def get_label_stats(df: pd.DataFrame) -> pd.DataFrame:
	return df["label"].value_counts().rename_axis("label").reset_index(name="count")
