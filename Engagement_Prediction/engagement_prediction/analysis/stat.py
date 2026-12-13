from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
	script_dir = Path(__file__).resolve().parent
	parser = argparse.ArgumentParser(
		description=(
			"Read parquet data and visualize the distribution of "
			"retweet_count across user-specified features."
		)
	)
	parser.add_argument(
		"-i",
    dest="input",
		type=str,
		default=str(script_dir / "data" / "cluster_3_tweets_with_is_weekend.parquet"),
		help="Path to input parquet file.",
	)
	parser.add_argument(
		"-y",
		dest="features",
		nargs="+",
		required=True,
		help="Feature columns to use as y-axis, e.g. -y actor_type,user_type",
	)
	parser.add_argument(
		"-x",
		type=str,
		default="retweet_count",
		help="Numeric column used as x-axis.",
	)
	parser.add_argument(
		"-o",
    dest="output_dir",
		type=str,
		default="outputs/feature_ratio_plots_cluster_3",
		help="Directory to save generated figures.",
	)
	return parser.parse_args()


def sanitize_filename(name: str) -> str:
	return "".join(c if c.isalnum() or c in {"_", "-"} else "_" for c in name)


def resolve_input_path(raw_input: str) -> Path:
	input_path = Path(raw_input).expanduser()
	if input_path.exists():
		return input_path

	script_dir = Path(__file__).resolve().parent
	fallback_path = script_dir / "data" / input_path.name
	if fallback_path.exists():
		print(f"[INFO] Input not found at '{raw_input}', fallback to '{fallback_path}'.")
		return fallback_path

	raise FileNotFoundError(
		f"Input parquet not found: {raw_input}. Tried: {input_path} and {fallback_path}"
	)


def prepare_dataframe(df: pd.DataFrame, feature: str, x_col: str) -> pd.DataFrame:
	work = df[[feature, x_col]].copy()
	work = work.dropna(subset=[feature, x_col])
	work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
	work = work.dropna(subset=[x_col])
	return work


def filter_categories(
	work: pd.DataFrame,
	feature: str,
	max_categories: int,
	min_samples: int,
) -> pd.DataFrame:
	counts = work[feature].value_counts()
	keep = counts[counts >= min_samples].head(max_categories).index
	return work[work[feature].isin(keep)].copy()


def plot_feature_distribution(
	work: pd.DataFrame,
	feature: str,
	x_col: str,
	output_dir: Path,
	clip_upper_quantile: float,
	dpi: int,
) -> Path:
	upper = work[x_col].quantile(clip_upper_quantile)
	clipped = work[work[x_col] <= upper].copy()

	def _interval_left_bound(value: object) -> float:
		text = str(value).strip()
		match = re.match(r"^[\(\[]\s*([^,]+)\s*,", text)
		if not match:
			return float("inf")
		raw_left = match.group(1).strip().lower()
		if raw_left in {"-inf", "-infinity"}:
			return float("-inf")
		if raw_left in {"inf", "+inf", "infinity", "+infinity"}:
			return float("inf")
		try:
			return float(raw_left)
		except ValueError:
			return float("inf")

	# For quantile-bin features (e.g., "(0.0, 3.0]"), keep natural numeric order.
	# Otherwise, preserve existing behavior: order by median x_col (descending).
	if feature.endswith("_bin"):
		order = sorted(clipped[feature].astype(str).dropna().unique().tolist(), key=_interval_left_bound)
	else:
		order = (
			clipped.groupby(feature)[x_col]
			.median()
			.sort_values(ascending=False)
			.index
			.tolist()
		)
	means = clipped.groupby(feature)[x_col].mean().reindex(order)

	plt.figure(figsize=(11, max(5, 0.5 * len(order) + 2)))
	sns.boxplot(
		data=clipped,
		x=x_col,
		y=feature,
		order=order,
		orient="h",
		showfliers=False,
	)
	sns.stripplot(
		data=clipped.sample(min(3000, len(clipped)), random_state=42),
		x=x_col,
		y=feature,
		order=order,
		orient="h",
		color="black",
		alpha=0.2,
		size=2,
	)
	plt.scatter(
		means.values,
		range(len(order)),
		color="red",
		marker="o",
		s=36,
		label="mean",
		zorder=4,
	)
	plt.legend(loc="lower right")

	plt.title(f"{x_col} distribution by {feature}")
	plt.xlabel(x_col)
	plt.ylabel(feature)
	plt.tight_layout()

	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{sanitize_filename(feature)}_vs_{sanitize_filename(x_col)}.png"
	plt.savefig(output_path, dpi=dpi)
	plt.close()
	return output_path


def main() -> None:
	args = parse_args()
	if len(args.features) == 1 and "," in args.features[0]:
		args.features = [feature.strip() for feature in args.features[0].split(",") if feature.strip()]

	input_path = resolve_input_path(args.input)

	df = pd.read_parquet(input_path)
	if args.x not in df.columns:
		raise KeyError(f"Column '{args.x}' not found in data.")

	missing_features = [feature for feature in args.features if feature not in df.columns]
	if missing_features:
		raise KeyError(f"Feature columns not found: {missing_features}")

	out_dir = Path(args.output_dir)
	saved_paths: list[Path] = []

	for feature in args.features:
		work = prepare_dataframe(df, feature=feature, x_col=args.x)
		max_categories = 20
		min_samples = 30
		clip_upper_quantile = 0.99
		dpi = 150
		work = filter_categories(
			work,
			feature=feature,
			max_categories=max_categories,
			min_samples=min_samples,
		)

		if work.empty:
			print(
				f"[SKIP] feature='{feature}': no valid rows after filtering "
				f"(min_samples={min_samples})."
			)
			continue

		output_path = plot_feature_distribution(
			work,
			feature=feature,
			x_col=args.x,
			output_dir=out_dir,
			clip_upper_quantile=clip_upper_quantile,
			dpi=dpi,
		)
		saved_paths.append(output_path)
		print(f"[OK] Saved plot: {output_path}")

	if not saved_paths:
		print("No plots generated. Please check your filters and input data.")
	else:
		print(f"Generated {len(saved_paths)} plot(s) in: {out_dir}")


if __name__ == "__main__":
	main()
