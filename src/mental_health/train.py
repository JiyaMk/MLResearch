from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .preprocess import clean_corpus
from .features import build_tfidf_vectorizer
from .models import make_models


@dataclass
class TrainConfig:
	labelled_dir: str
	output_dir: str
	test_size: float = 0.2
	random_state: int = 42


def prepare_data(labelled_dir: str, test_size: float, random_state: int) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
	from .data import load_labelled_dataset

	df = load_labelled_dataset(labelled_dir)
	df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
	# Filter out labels with < 2 samples to allow stratified split
	label_counts = df["label"].astype(str).value_counts()
	valid_labels = set(label_counts[label_counts >= 2].index)
	if len(valid_labels) < 2:
		raise ValueError("Not enough label support for stratified split (need >=2 classes with >=2 samples).")
	df = df[df["label"].astype(str).isin(valid_labels)].reset_index(drop=True)

	texts = clean_corpus(df["text"].tolist())
	labels = df["label"].astype(str)
	return train_test_split(
		pd.Series(texts), labels, test_size=test_size, random_state=random_state, stratify=labels
	)


def train_and_evaluate(config: TrainConfig) -> pd.DataFrame:
	X_train, X_test, y_train, y_test = prepare_data(config.labelled_dir, config.test_size, config.random_state)
	label_set = sorted(list(set(y_train) | set(y_test)))
	num_classes = len(label_set)

	vectorizer = build_tfidf_vectorizer()
	models = make_models(num_classes)

	# Label encoder for models that require numeric labels (XGBoost)
	le = LabelEncoder().fit(label_set)

	results: List[Dict[str, object]] = []

	for name, model in models.items():
		pipe = Pipeline([
			("tfidf", vectorizer),
			("clf", model),
		])
		if name == "XGBoost":
			pipe.fit(X_train, le.transform(y_train))
			y_pred_num = pipe.predict(X_test)
			y_pred = le.inverse_transform(y_pred_num)
		else:
			pipe.fit(X_train, y_train)
			y_pred = pipe.predict(X_test)

		acc = accuracy_score(y_test, y_pred)
		f1m = f1_score(y_test, y_pred, average="macro")
		report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
		cm = confusion_matrix(y_test, y_pred, labels=label_set)

		# Save per-model artifacts
		os.makedirs(config.output_dir, exist_ok=True)
		pd.DataFrame(cm, index=label_set, columns=label_set).to_csv(os.path.join(config.output_dir, f"confusion_{name}.csv"))
		pd.DataFrame(report).T.to_csv(os.path.join(config.output_dir, f"report_{name}.csv"))

		results.append({
			"model": name,
			"accuracy": round(float(acc), 4),
			"f1_macro": round(float(f1m), 4),
		})

	return pd.DataFrame(results).sort_values(by=["f1_macro", "accuracy"], ascending=False).reset_index(drop=True)


def cross_validate(labelled_dir: str, n_splits: int = 5, random_state: int = 42) -> pd.DataFrame:
	from .data import load_labelled_dataset

	df = load_labelled_dataset(labelled_dir)
	df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
	label_counts = df["label"].astype(str).value_counts()
	valid_labels = set(label_counts[label_counts >= 2].index)
	df = df[df["label"].astype(str).isin(valid_labels)].reset_index(drop=True)

	texts = pd.Series(clean_corpus(df["text"].tolist()))
	labels = df["label"].astype(str)
	label_set = sorted(labels.unique().tolist())
	num_classes = len(label_set)

	vectorizer = build_tfidf_vectorizer()
	models = make_models(num_classes)
	le = LabelEncoder().fit(label_set)

	skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

	rows: List[Dict[str, object]] = []
	for fold, (tr, te) in enumerate(skf.split(texts, labels), start=1):
		X_tr, X_te = texts.iloc[tr], texts.iloc[te]
		y_tr, y_te = labels.iloc[tr], labels.iloc[te]
		for name, model in models.items():
			pipe = Pipeline([
				("tfidf", vectorizer),
				("clf", model),
			])
			if name == "XGBoost":
				pipe.fit(X_tr, le.transform(y_tr))
				y_pred = le.inverse_transform(pipe.predict(X_te))
			else:
				pipe.fit(X_tr, y_tr)
				y_pred = pipe.predict(X_te)
			rows.append({
				"fold": fold,
				"model": name,
				"accuracy": accuracy_score(y_te, y_pred),
				"f1_macro": f1_score(y_te, y_pred, average="macro"),
			})

	cv = pd.DataFrame(rows)
	agg = cv.groupby("model").agg(
		accuracy_mean=("accuracy", "mean"),
		accuracy_std=("accuracy", "std"),
		f1_macro_mean=("f1_macro", "mean"),
		f1_macro_std=("f1_macro", "std"),
	).reset_index().sort_values(by=["f1_macro_mean", "accuracy_mean"], ascending=False)
	return agg


def simple_tune_lr_svm(labelled_dir: str, random_state: int = 42) -> pd.DataFrame:
	"""Small sweep over C and n-gram ranges for LR and LinearSVM using 3-fold CV."""
	from .data import load_labelled_dataset
	from sklearn.model_selection import StratifiedKFold

	df = load_labelled_dataset(labelled_dir)
	df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
	label_counts = df["label"].astype(str).value_counts()
	valid_labels = set(label_counts[label_counts >= 2].index)
	df = df[df["label"].astype(str).isin(valid_labels)].reset_index(drop=True)

	texts = pd.Series(clean_corpus(df["text"].tolist()))
	labels = df["label"].astype(str)
	label_set = sorted(labels.unique().tolist())

	param_grid = []
	for analyzer, ngr in [("char_wb", (3, 5)), ("word", (1, 2))]:
		for C in [0.5, 1.0, 2.0, 4.0]:
			param_grid.append({"analyzer": analyzer, "ngram_range": ngr, "C": C, "model": "LogReg"})
			param_grid.append({"analyzer": analyzer, "ngram_range": ngr, "C": C, "model": "LinearSVM"})

	skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
	rows: List[Dict[str, object]] = []
	for params in param_grid:
		from sklearn.linear_model import LogisticRegression
		from sklearn.svm import LinearSVC
		from sklearn.feature_extraction.text import TfidfVectorizer

		vec = TfidfVectorizer(analyzer=params["analyzer"], ngram_range=params["ngram_range"], min_df=2, sublinear_tf=True)
		clf = LogisticRegression(max_iter=1000, C=params["C"], n_jobs=-1, class_weight="balanced") if params["model"] == "LogReg" else LinearSVC(C=params["C"], class_weight="balanced")
		pipe = Pipeline([("tfidf", vec), ("clf", clf)])
		fold_scores: List[float] = []
		for tr, te in skf.split(texts, labels):
			X_tr, X_te = texts.iloc[tr], texts.iloc[te]
			y_tr, y_te = labels.iloc[tr], labels.iloc[te]
			pipe.fit(X_tr, y_tr)
			y_pred = pipe.predict(X_te)
			fold_scores.append(f1_score(y_te, y_pred, average="macro"))
		rows.append({
			"model": params["model"],
			"analyzer": params["analyzer"],
			"ngram_range": str(params["ngram_range"]),
			"C": params["C"],
			"f1_macro_mean": float(np.mean(fold_scores)),
			"f1_macro_std": float(np.std(fold_scores)),
		})
	return pd.DataFrame(rows).sort_values(by=["f1_macro_mean"], ascending=False).reset_index(drop=True)
