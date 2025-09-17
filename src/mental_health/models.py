from __future__ import annotations

from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def make_models(num_classes: int) -> Dict[str, object]:
	models: Dict[str, object] = {}
	# Strong linear baselines
	models["LogReg"] = LogisticRegression(
		max_iter=1000,
		C=2.0,
		n_jobs=-1,
		class_weight="balanced" if num_classes > 2 else None,
	)
	models["LinearSVM"] = LinearSVC(
		C=1.0,
		class_weight="balanced" if num_classes > 2 else None,
	)
	# Probabilistic baseline
	models["MultinomialNB"] = MultinomialNB(alpha=0.5)
	# Tree ensembles
	models["RandomForest"] = RandomForestClassifier(
		n_estimators=300,
		max_depth=None,
		n_jobs=-1,
		class_weight="balanced_subsample" if num_classes > 2 else None,
		random_state=42,
	)
	models["XGBoost"] = XGBClassifier(
		n_estimators=400,
		max_depth=6,
		learning_rate=0.1,
	
tree_method="hist",
		objective="multi:softprob" if num_classes > 2 else "binary:logistic",
		eval_metric="mlogloss" if num_classes > 2 else "logloss",
		n_jobs=-1,
		random_state=42,
	)
	return models
