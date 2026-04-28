from __future__ import annotations

"""
Automatically filters MU-SID images using:
  1. GroundTruth.csv annotations (c1 != 0 → has bounding box)
  2. ResNet50 ImageNet classifier — rejects images where boat/ship classes appear in top-5
  3. Low water_pct threshold from the CSV

Writes musid_rejected.txt for use by build_combined_dataset.py.
"""

import argparse
from pathlib import Path

import kagglehub
import pandas as pd
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ImageNet label keywords that indicate a vessel / obstacle on water
BOAT_KEYWORDS = {
    "boat", "ship", "sail", "canoe", "yacht", "liner", "catamaran",
    "pontoon", "speedboat", "ferry", "vessel", "barge", "tugboat",
    "kayak", "gondola", "lifeboat", "raft", "submarine", "pirate",
    "container", "destroyer", "fireboat", "motorboat", "rowboat",
    "schooner", "trimaran", "dinghy", "skiff", "steamboat", "houseboat",
}

_preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _load_imagenet_labels() -> list[str]:
    from torchvision.models import ResNet50_Weights
    return ResNet50_Weights.IMAGENET1K_V2.meta["categories"]


def _is_boat_image(label_list: list[str]) -> bool:
    for lbl in label_list:
        if any(kw in lbl.lower() for kw in BOAT_KEYWORDS):
            return True
    return False


def run(args: argparse.Namespace) -> None:
    root = Path(kagglehub.dataset_download(
        "umairatwork/manzoorumair-sea-image-dataset-musid"
    ))
    musid_dir = root / "MU-SID" / "MU-SID"
    csv_path = root / "GroundTruth.csv"

    all_imgs = sorted(musid_dir.glob("*.JPG")) + sorted(musid_dir.glob("*.jpg"))
    print(f"Total MU-SID images: {len(all_imgs)}")

    # ── Step 1: CSV-based rejection ───────────────────────────────────────────
    gt = pd.read_csv(csv_path, header=None)
    gt.columns = ["image", "c1", "c2", "c3", "c4", "c5", "c6", "water_pct"]
    gt["image"] = gt["image"].astype(str)

    annotated = set(gt[gt["c1"] != 0]["image"].tolist())
    low_water = set(gt[gt["water_pct"] < args.min_water_pct]["image"].tolist())
    csv_rejected = annotated | low_water

    rejected: set[str] = set()
    for p in all_imgs:
        if p.stem in csv_rejected:
            rejected.add(str(p))

    print(f"CSV rejected: {len(rejected)}  "
          f"({len(annotated)} annotated + {len(low_water)} low water_pct, overlap removed)")

    # ── Step 2: ResNet50 classifier ───────────────────────────────────────────
    print("\nLoading ResNet50 (downloads weights on first run ~100 MB)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.eval().to(device)
    categories = _load_imagenet_labels()

    remaining = [p for p in all_imgs if str(p) not in rejected]
    print(f"Running classifier on {len(remaining)} remaining images...")

    nn_rejected = []
    for i, img_path in enumerate(remaining):
        if i % 100 == 0:
            print(f"  {i}/{len(remaining)}  ({len(nn_rejected)} flagged so far)")

        try:
            img = Image.open(img_path).convert("RGB")
            x = _preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
            top5_idx = logits[0].topk(5).indices.tolist()
            top5_labels = [categories[i] for i in top5_idx]

            if _is_boat_image(top5_labels):
                nn_rejected.append(str(img_path))
                if args.verbose:
                    print(f"    FLAGGED {img_path.name}: {top5_labels[:3]}")
        except Exception as e:
            print(f"  Error on {img_path.name}: {e}")

    rejected |= set(nn_rejected)
    print(f"\nClassifier flagged: {len(nn_rejected)} additional images")
    print(f"Total rejected: {len(rejected)} / {len(all_imgs)}")
    print(f"Kept as normal: {len(all_imgs) - len(rejected)}")

    out = _PROJECT_ROOT / "data" / "musid_rejected.txt"
    out.write_text("\n".join(sorted(rejected)), encoding="utf-8")
    print(f"\nSaved to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-filter MU-SID dataset using ResNet50.")
    parser.add_argument("--min-water-pct", type=float, default=75.0,
                        help="Reject images with water_pct below this (default: 75)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print top-3 labels for every flagged image")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
