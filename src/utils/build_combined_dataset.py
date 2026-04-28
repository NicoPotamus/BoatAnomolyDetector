from __future__ import annotations

"""
Builds data/combined_data/pairs.csv from:
  - MaSTr1325  (paired_data/pairs.csv, already processed)
  - LaRS        (lars_images/{train,val,test}/images/*.jpg +
                 lars_annotations/{train,val,test}/semantic_masks/*.png)
  - MU-SID      (Kaggle sea image dataset — no masks, all treated as normal)

Output columns: id, image, label, source, condition
  condition: "calm" or "choppy"
  - LaRS: from image_annotations.json (still → calm, moderate/rough → choppy)
  - MaSTr1325: "choppy" (European coastal USV, typically moderate waves)
  - MU-SID: "calm" (open-sea photos selected for fair conditions)
"""

import argparse
import json
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_lars_conditions(lars_ann_root: Path) -> dict[str, str]:
    """Returns {filename: 'calm'|'choppy'} for all LaRS images."""
    conditions: dict[str, str] = {}
    for split in ("train", "val", "test"):
        ann_file = lars_ann_root / split / "image_annotations.json"
        if not ann_file.exists():
            continue
        with open(ann_file) as f:
            data = json.load(f)
        for ann in data["annotations"]:
            waves = ann["labels"].get("waves")
            cond = "calm" if waves == "still" else "choppy"
            conditions[ann["file_name"]] = cond
    return conditions


def _mastr_rows(mastr_csv: Path, project_root: Path) -> pd.DataFrame:
    df = pd.read_csv(mastr_csv)
    paired_dir = mastr_csv.parent

    rows = []
    for r in df.itertuples(index=False):
        img_abs = (paired_dir / r.image).resolve()
        lbl_abs = (paired_dir / r.label).resolve()
        rows.append({
            "id": f"mastr_{r.id}",
            "image": str(img_abs.relative_to(project_root)),
            "label": str(lbl_abs.relative_to(project_root)),
            "source": "mastr",
            "condition": "choppy",  # European coastal USV — typically moderate waves
        })
    return pd.DataFrame(rows)


def _lars_rows(lars_img_root: Path, lars_ann_root: Path, project_root: Path) -> pd.DataFrame:
    conditions = _load_lars_conditions(lars_ann_root)
    rows = []
    for split in ("train", "val", "test"):
        img_dir = lars_img_root / split / "images"
        mask_dir = lars_ann_root / split / "semantic_masks"
        if not img_dir.exists() or not mask_dir.exists():
            continue

        mask_index = {p.stem: p for p in mask_dir.glob("*.png")}

        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            mask_path = mask_index.get(stem)
            if mask_path is None:
                continue
            rows.append({
                "id": f"lars_{stem}",
                "image": str(img_path.resolve().relative_to(project_root)),
                "label": str(mask_path.resolve().relative_to(project_root)),
                "source": "lars",
                "condition": conditions.get(img_path.name, "choppy"),
            })

    return pd.DataFrame(rows)


def _musid_rows() -> pd.DataFrame:
    try:
        import kagglehub
        musid_root = Path(kagglehub.dataset_download(
            "umairatwork/manzoorumair-sea-image-dataset-musid"
        )) / "MU-SID" / "MU-SID"
    except Exception as e:
        print(f"  Skipping MU-SID (kagglehub error: {e})")
        return pd.DataFrame()

    rejected: set[str] = set()
    rejected_file = _PROJECT_ROOT / "data" / "musid_rejected.txt"
    if rejected_file.exists():
        rejected = {l.strip() for l in rejected_file.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"  Excluding {len(rejected)} rejected images from musid_rejected.txt")

    imgs = sorted(musid_root.glob("*.JPG")) + sorted(musid_root.glob("*.jpg"))
    rows = [
        {"id": f"musid_{p.stem}", "image": str(p), "label": "", "source": "musid", "condition": "calm"}
        for p in imgs if str(p) not in rejected
    ]
    return pd.DataFrame(rows)


def build(args: argparse.Namespace) -> None:
    root = _PROJECT_ROOT
    mastr_csv = (root / args.mastr_csv).resolve()
    lars_img_root = (root / args.lars_images).resolve()
    lars_ann_root = (root / args.lars_annotations).resolve()
    out_dir = (root / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Reading MaSTr1325 ...")
    mastr_df = _mastr_rows(mastr_csv, root)
    print(f"  {len(mastr_df)} pairs  (condition: choppy)")

    print("Reading LaRS ...")
    lars_df = _lars_rows(lars_img_root, lars_ann_root, root)
    calm_lars = (lars_df["condition"] == "calm").sum()
    print(f"  {len(lars_df)} pairs  ({calm_lars} calm, {len(lars_df)-calm_lars} choppy)")

    print("Reading MU-SID (Kaggle sea images) ...")
    musid_df = _musid_rows()
    print(f"  {len(musid_df)} images  (condition: calm)")

    combined = pd.concat([mastr_df, lars_df, musid_df], ignore_index=True)
    print(f"\nCombined: {len(combined)} total")

    out_csv = out_dir / "pairs.csv"
    combined.to_csv(out_csv, index=False)
    print(f"Saved to {out_csv}")

    print("\nBy source + condition:")
    print(combined.groupby(["source", "condition"]).size().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build combined MaSTr+LaRS+MU-SID pairs.csv")
    parser.add_argument("--mastr-csv", default="data/paired_data/pairs.csv")
    parser.add_argument("--lars-images", default="data/lars_images")
    parser.add_argument("--lars-annotations", default="data/lars_annotations")
    parser.add_argument("--out", default="data/combined_data")
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
