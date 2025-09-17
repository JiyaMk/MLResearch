import argparse
import os

from .train import TrainConfig, train_and_evaluate, cross_validate, simple_tune_lr_svm


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Mental health text classification experiments")
	p.add_argument("--data", required=True, help="Path to labelled CSV directory")
	p.add_argument("--out", default="results", help="Output directory to save reports")
	p.add_argument("--test_size", type=float, default=0.2)
	p.add_argument("--seed", type=int, default=42)
	p.add_argument("--mode", choices=["holdout", "cv", "tune"], default="holdout", help="Run a single split, cross-validation, or simple tuning")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	os.makedirs(args.out, exist_ok=True)
	if args.mode == "holdout":
		cfg = TrainConfig(labelled_dir=args.data, output_dir=args.out, test_size=args.test_size, random_state=args.seed)
		results = train_and_evaluate(cfg)
		print("\nModel comparison (holdout):")
		print(results.to_string(index=False))
		results.to_csv(os.path.join(args.out, "comparison.csv"), index=False)
	elif args.mode == "cv":
		cv = cross_validate(args.data, n_splits=5, random_state=args.seed)
		print("\nCross-validated results (5-fold):")
		print(cv.to_string(index=False))
		cv.to_csv(os.path.join(args.out, "cv_results.csv"), index=False)
	else:  # tune
		tab = simple_tune_lr_svm(args.data, random_state=args.seed)
		print("\nTuning results (3-fold CV):")
		print(tab.head(20).to_string(index=False))
		tab.to_csv(os.path.join(args.out, "tune_lr_svm.csv"), index=False)


if __name__ == "__main__":
	main()
