from __future__ import annotations  # lets us write "str | Path" on Python < 3.10

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

OBSTACLE_THRESH = 0.20  # images with >= 20% obstacle pixels are labelled anomaly
                        # Shoreline (class 0) is normal for coastal USV — only flag
                        # images where obstacles dominate a large portion of the frame.
IMG_SIZE = (256, 192)   # (width, height) — downscaled for speed

# Walk up from src/dataset.py → src/ → project root, so all other paths can be relative to it
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _obstacle_fraction(mask_path: str) -> float:
    mask = np.array(Image.open(mask_path))       # load mask PNG as a 2-D array of integer class labels
    return float((mask == 0).sum()) / mask.size  # count pixels labelled 0 (obstacle), divide by total pixels


# get location of kaggle data
def _resolve(base_dir: Path, path_str: str) -> Path:
    """Return absolute path. Absolute paths (e.g. kaggle cache) are used as-is."""
    p = Path(path_str)
    if p.is_absolute():         # kaggle/external paths are already absolute — use them directly
        return p
    candidate = base_dir / path_str
    if candidate.exists():      # try relative to whatever base_dir was passed in
        return candidate
    return _PROJECT_ROOT / path_str  # last resort: treat as relative to the project root


# add 2 columns to the dataframe: obstacle fraction and anomaly label
def _label_rows(df: pd.DataFrame, base_dir: Path) -> pd.DataFrame:
    fracs = []
    for row in df.itertuples(index=False):  # fast way of iterating over rows, gives attribute access (row.label)
        lbl = str(row.label) if not pd.isna(row.label) else ""  # MU-SID rows have no mask — label cell is NaN
        if not lbl.strip():
            # No mask available (e.g. MU-SID) — treat as normal water image
            fracs.append(0.0)
        else:
            mask_path = _resolve(base_dir, lbl)
            fracs.append(_obstacle_fraction(str(mask_path)))
    df = df.copy()  # make a copy so we don't mutate the dataframe that was passed in (pandas warns if you skip this)
    df["obstacle_frac"] = fracs
    df["anomaly"] = (df["obstacle_frac"] >= OBSTACLE_THRESH).astype(int)  # boolean column → 1/0 integer column
    return df


class WaterDataset(Dataset):
    """
    splits:
      "train"        — normal images, first 80%
      "test_normal"  — normal images, last 20%
      "test_anomaly" — all anomaly images

    condition: None (all), "calm", or "choppy" — filters by the condition
    column added by build_combined_dataset.py.
    handles batching, shuffling, and parallel loading automatically
    """

    def __init__(
        self,
        csv_path: str | Path = "data/combined_data/pairs.csv",
        base_dir: str | Path | None = None,
        split: str = "train",
        condition: str | None = None,
        transform=None,
    ) -> None:
        csv_path = Path(csv_path)
        self.base_dir = Path(base_dir) if base_dir is not None else _PROJECT_ROOT
        self.split = split
        self.condition = condition

        df = pd.read_csv(csv_path)

        # Filter by condition if requested and column exists
        if condition is not None and "condition" in df.columns:
            df = df[df["condition"] == condition].reset_index(drop=True)  # reset_index renumbers rows from 0 after filtering

        df = _label_rows(df, self.base_dir)  # adds "obstacle_frac" and "anomaly" columns

        # separate normal and anomaly images so we can split them independently
        normal = df[df["anomaly"] == 0].reset_index(drop=True)
        anomaly = df[df["anomaly"] == 1].reset_index(drop=True)

        cut = int(len(normal) * 0.8)  # row index where the 80/20 train/test boundary falls
        if split == "train":
            self.df = normal.iloc[:cut].reset_index(drop=True)   # iloc selects rows by integer position; [:cut] = first 80%
        elif split == "test_normal":
            self.df = normal.iloc[cut:].reset_index(drop=True)   # [cut:] = last 20%
        elif split == "test_anomaly":
            self.df = anomaly  # all anomaly images go to the anomaly test set
        else:
            raise ValueError(f"Unknown split: {split!r}")  # !r wraps the bad value in quotes in the error message

        self.labels = self.df["anomaly"].tolist()  # cache as a plain list so __getitem__ doesn't hit pandas on every call

        if transform is not None:
            self.transform = transform  # caller supplied a custom pipeline — use it as-is
        elif split == "train":
            self.transform = T.Compose([
                T.Resize(IMG_SIZE[::-1]),           # [::-1] reverses (W,H) to (H,W) — torchvision expects height first
                T.RandomHorizontalFlip(),           # randomly mirror the image left-right for augmentation
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),  # random lighting and colour shifts
                T.ToTensor(),                       # converts PIL image to a (C, H, W) float tensor scaled to [0, 1]
            ])
        else:
            self.transform = T.Compose([
                T.Resize(IMG_SIZE[::-1]),  # same resize, but no augmentation for eval/test
                T.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.df)  # PyTorch calls this to know how many samples are in the dataset

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]                          # look up the row by integer position
        img_path = _resolve(self.base_dir, row["image"])
        img = Image.open(img_path).convert("RGB")        # convert ensures greyscale images still come out as 3 channels
        return self.transform(img), self.labels[idx]     # returns (image tensor, 0-or-1 label) — what DataLoader expects


def _print_stats(csv_path: Path, base_dir: Path, label: str) -> None:
    df = pd.read_csv(csv_path)
    df = _label_rows(df, base_dir)
    n_normal = (df["anomaly"] == 0).sum()
    n_anomaly = (df["anomaly"] == 1).sum()
    print(f"\n=== {label} ===")
    print(f"Total images : {len(df)}")
    print(f"Normal       : {n_normal}  ({100*n_normal/len(df):.1f}%)")  # :.1f formats the float to 1 decimal place
    print(f"Anomaly      : {n_anomaly}  ({100*n_anomaly/len(df):.1f}%)")
    print(f"Train split  : {int(n_normal*0.8)} images")
    print(f"Test normal  : {n_normal - int(n_normal*0.8)} images")
    print(f"Test anomaly : {n_anomaly} images")
    if "condition" in df.columns:
        print("\nBy condition:")
        for cond, grp in df.groupby("condition"):  # groupby splits the dataframe into one sub-table per unique condition
            nn = (grp["anomaly"] == 0).sum()
            na = (grp["anomaly"] == 1).sum()
            print(f"  {cond:8s}: {nn} normal, {na} anomaly")  # :8s pads the string to 8 chars so columns line up


if __name__ == "__main__":
    root = _PROJECT_ROOT
    combined_csv = root / "data" / "combined_data" / "pairs.csv"
    mastr_csv = root / "data" / "paired_data" / "pairs.csv"

    if combined_csv.exists():
        _print_stats(combined_csv, root, "Combined dataset")
    elif mastr_csv.exists():
        _print_stats(mastr_csv, root / "paired_data", "MaSTr1325 only")
    else:
        print("No pairs.csv found. Run build_combined_dataset.py first.")
