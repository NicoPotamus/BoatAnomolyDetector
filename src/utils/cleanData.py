from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def image_key(path: Path) -> str:
	return path.stem.lower()


def label_key(path: Path) -> str:
	stem = path.stem.lower()
	if stem.endswith("m"):
		stem = stem[:-1]
	return stem


def build_photos_df(photos_dir: Path) -> pd.DataFrame:
	photos = sorted(photos_dir.rglob("*.jpg"))
	rows = [{"id": image_key(p), "src_img": str(p), "image_name": p.name} for p in photos]
	df = pd.DataFrame(rows)
	if df.empty:
		return pd.DataFrame(columns=["id", "src_img", "image_name"])
	return df.drop_duplicates(subset=["id"], keep="first")


def build_labels_df(labels_dir: Path) -> pd.DataFrame:
	labels = sorted(labels_dir.rglob("*.png"))
	rows = [{"id": label_key(p), "src_lbl": str(p), "label_name": p.name} for p in labels]
	df = pd.DataFrame(rows)
	if df.empty:
		return pd.DataFrame(columns=["id", "src_lbl", "label_name"])
	return df.drop_duplicates(subset=["id"], keep="first")


def clean_and_pair(
	photos_dir: Path,
	labels_dir: Path,
	output_dir: Path,
	copy_files: bool = True,
) -> None:
	photos_df = build_photos_df(photos_dir)
	labels_df = build_labels_df(labels_dir)

	pairs_df = photos_df.merge(labels_df, on="id", how="inner").sort_values("id")
	photos_only_df = photos_df.merge(labels_df[["id"]], on="id", how="left", indicator=True)
	labels_only_df = labels_df.merge(photos_df[["id"]], on="id", how="left", indicator=True)

	unmatched_photos = photos_only_df.loc[photos_only_df["_merge"] == "left_only", "id"].sort_values()
	unmatched_labels = labels_only_df.loc[labels_only_df["_merge"] == "left_only", "id"].sort_values()

	out_images = output_dir / "images"
	out_labels = output_dir / "labels"
	out_images.mkdir(parents=True, exist_ok=True)
	out_labels.mkdir(parents=True, exist_ok=True)

	image_rel_paths: list[str] = []
	label_rel_paths: list[str] = []

	for row in pairs_df.itertuples(index=False):
		src_img = Path(row.src_img)
		src_lbl = Path(row.src_lbl)

		dst_img = out_images / row.image_name
		dst_lbl = out_labels / row.label_name

		if copy_files:
			shutil.copy2(src_img, dst_img)
			shutil.copy2(src_lbl, dst_lbl)

		image_rel_paths.append(str(dst_img.relative_to(output_dir)))
		label_rel_paths.append(str(dst_lbl.relative_to(output_dir)))

	manifest_df = pd.DataFrame(
		{
			"id": pairs_df["id"],
			"image": image_rel_paths,
			"label": label_rel_paths,
		}
	)

	pairs_csv = output_dir / "pairs.csv"
	manifest_df.to_csv(pairs_csv, index=False)

	(output_dir / "unmatched_photos.txt").write_text(
		"\n".join(unmatched_photos.astype(str).tolist()), encoding="utf-8"
	)
	(output_dir / "unmatched_labels.txt").write_text(
		"\n".join(unmatched_labels.astype(str).tolist()), encoding="utf-8"
	)

	print(f"Photos found: {len(photos_df)}")
	print(f"Labels found: {len(labels_df)}")
	print(f"Paired samples: {len(pairs_df)}")
	print(f"Unmatched photos: {len(unmatched_photos)}")
	print(f"Unmatched labels: {len(unmatched_labels)}")
	print(f"Saved paired dataset to: {output_dir}")
	print(f"Manifest: {pairs_csv}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Clean MaSTr1325 data and pair each photo with its label.")
	parser.add_argument("--photos", default="data/photos", help="Path to photo directory (.jpg)")
	parser.add_argument("--labels", default="data/labels", help="Path to label directory (.png)")
	parser.add_argument("--out", default="data/paired_data", help="Output directory")
	parser.add_argument(
		"--no-copy",
		action="store_true",
		help="Only build pairs.csv and reports without copying files",
	)
	args = parser.parse_args()

	root = _PROJECT_ROOT
	photos_dir = (root / args.photos).resolve()
	labels_dir = (root / args.labels).resolve()
	output_dir = (root / args.out).resolve()

	if not photos_dir.exists():
		raise FileNotFoundError(f"Photos directory not found: {photos_dir}")
	if not labels_dir.exists():
		raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

	clean_and_pair(
		photos_dir=photos_dir,
		labels_dir=labels_dir,
		output_dir=output_dir,
		copy_files=not args.no_copy,
	)


if __name__ == "__main__":
	main()
