from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from .dataset import WaterDataset
from .model import VAE, build_model


def _patch_scores(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    patch_size: int,
    vertical_gamma: float = 1.0,
) -> np.ndarray:
    """
    Anomaly score = 95th-pct patch MSE / mean patch MSE (concentration ratio).
    A localized obstacle causes the 95th pct to spike far above the mean.
    Uniform choppy-water noise keeps the ratio low, avoiding false positives.
    """
    scores = []
    model.eval()
    with torch.no_grad():  # no gradients needed — we're only doing inference
        for imgs, _ in loader:
            imgs = imgs.to(device)
            if isinstance(model, VAE):
                recon, _, _ = model(imgs)  # VAE returns (reconstruction, mu, logvar) — discard the last two
            else:
                recon = model(imgs)

            # Per-pixel MSE averaged over channels → (B, H, W)
            pixel_err = F.mse_loss(recon, imgs, reduction="none").mean(dim=1)  # reduction="none" keeps per-pixel errors instead of collapsing to a scalar

            B, H, W = pixel_err.shape
            H_trim = (H // patch_size) * patch_size  # round down so the image divides evenly into patches
            W_trim = (W // patch_size) * patch_size
            pixel_err = pixel_err[:, :H_trim, :W_trim]  # crop off any remainder that wouldn't fill a full patch

            # Unfold into non-overlapping patches → (B, nH, nW)
            patches = (
                pixel_err
                .unfold(1, patch_size, patch_size)  # slide a window of size patch_size along the height dimension
                .unfold(2, patch_size, patch_size)  # then along the width dimension — result is a grid of patches
            )
            nH, nW = patches.shape[1], patches.shape[2]
            patch_err = patches.flatten(3).mean(dim=-1)  # flatten each patch's pixels then average them → (B, nH, nW)

            # Vertical position weights: bottom rows (close water) weight=1,
            # top rows (distant horizon) weight→0. gamma controls roll-off.
            row_idx = torch.arange(nH, dtype=torch.float32, device=device)  # [0, 1, 2, ..., nH-1]
            weights = ((row_idx / max(nH - 1, 1)) ** vertical_gamma
                       ).view(1, nH, 1)  # normalise to [0,1], apply gamma curve, then reshape to broadcast over batch and columns
            flat_w = (patch_err * weights).flatten(1)  # apply weights and flatten to (B, nH*nW)

            # 95th-pct of vertically-weighted patch errors
            batch_scores = torch.quantile(flat_w, 0.95, dim=1)  # one score per image — high value means a localised spike in error
            scores.extend(batch_scores.cpu().tolist())  # move results off GPU and collect as plain Python floats

    return np.array(scores)


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)  # map_location ensures weights land on the right device even if saved on GPU
    model = build_model(ckpt["model"]).to(device)
    model.load_state_dict(ckpt["state_dict"])  # load the saved weights into the freshly created model
    model.eval()
    print(f"Loaded {ckpt['model'].upper()} from {args.checkpoint}")
    print(f"Patch size: {args.patch_size}px")

    ds_normal = WaterDataset(args.csv, args.base_dir, split="test_normal")
    ds_anomaly = WaterDataset(args.csv, args.base_dir, split="test_anomaly")
    print(f"Test normal : {len(ds_normal)} images")
    print(f"Test anomaly: {len(ds_anomaly)} images")

    loader_n = DataLoader(ds_normal, batch_size=args.batch, shuffle=False, num_workers=0)
    loader_a = DataLoader(ds_anomaly, batch_size=args.batch, shuffle=False, num_workers=0)

    scores_normal = _patch_scores(model, loader_n, device, args.patch_size, args.vertical_gamma)
    scores_anomaly = _patch_scores(model, loader_a, device, args.patch_size, args.vertical_gamma)

    all_scores = np.concatenate([scores_normal, scores_anomaly])          # merge into one array for metric calculations
    all_labels = np.array([0] * len(scores_normal) + [1] * len(scores_anomaly))  # ground truth: 0=normal, 1=anomaly

    # Threshold sweep — helps choose the right operating point
    print(f"\n{'Pct':>4}  {'Threshold':>10}  {'Recall':>7}  {'Precision':>9}  {'F1':>7}  {'FP':>5}  {'FN':>5}")
    print("-" * 60)
    for pct in [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]:
        t = float(np.percentile(scores_normal, pct))    # threshold = the pct-th percentile of normal image scores
        p = (all_scores > t).astype(int)               # predict anomaly wherever the score exceeds the threshold
        rec = recall_score(all_labels, p, zero_division=0)
        prec = precision_score(all_labels, p, zero_division=0)
        f1_ = f1_score(all_labels, p, zero_division=0)
        cm_ = confusion_matrix(all_labels, p)
        fp = cm_[0, 1]  # false positives: normal images wrongly flagged as anomaly
        fn = cm_[1, 0]  # false negatives: anomaly images the model missed
        marker = " ←" if pct == args.threshold_pct else ""  # mark whichever row matches the chosen threshold
        print(f"{pct:>4}  {t:>10.6f}  {rec:>7.3f}  {prec:>9.3f}  {f1_:>7.3f}  {fp:>5}  {fn:>5}{marker}")  # :>N right-aligns each column
    print()

    threshold = float(np.percentile(scores_normal, args.threshold_pct))  # the actual threshold used for final metrics
    print(f"Using threshold at {args.threshold_pct}th pct of normal scores: {threshold:.6f}")
    preds = (all_scores > threshold).astype(int)  # convert continuous scores to binary predictions

    acc = accuracy_score(all_labels, preds)
    prec = precision_score(all_labels, preds, zero_division=0)
    rec = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_scores)  # AUC uses raw scores (not binary preds) — threshold-independent measure of separation
    cm = confusion_matrix(all_labels, preds)     # 2×2 matrix: [[TN, FP], [FN, TP]]

    score_label = f"patch-{args.patch_size}px 95th-pct MSE"
    report = (                                   # build the report as one string so it can be both printed and saved
        f"Model       : {ckpt['model'].upper()}\n"
        f"Checkpoint  : {args.checkpoint}\n"
        f"Score       : {score_label}\n"
        f"Threshold   : {threshold:.6f}  ({args.threshold_pct}th pct of test-normal scores)\n\n"
        f"Accuracy    : {acc:.4f}\n"
        f"Precision   : {prec:.4f}\n"
        f"Recall      : {rec:.4f}\n"
        f"F1          : {f1:.4f}\n"
        f"ROC-AUC     : {auc:.4f}\n\n"
        f"Confusion matrix (rows=true, cols=pred):\n"
        f"            Normal  Anomaly\n"
        f"  Normal  {cm[0,0]:8d}  {cm[0,1]:7d}\n"  # cm[0,0]=TN, cm[0,1]=FP
        f"  Anomaly {cm[1,0]:8d}  {cm[1,1]:7d}\n"  # cm[1,0]=FN, cm[1,1]=TP
    )
    print("\n" + report)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "report.txt"
    report_path.write_text(report, encoding="utf-8")  # write_text saves the string directly to disk
    print(f"Report saved to {report_path}")

    # ROC curve — plots true positive rate vs false positive rate at every possible threshold
    fpr, tpr, _ = roc_curve(all_labels, all_scores)  # _ discards the threshold values we don't need
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--")  # diagonal reference line representing random guessing
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {ckpt['model'].upper()} ({score_label})")
    ax.legend()
    fig.tight_layout()
    roc_path = out_dir / "roc_curve.png"
    fig.savefig(roc_path)
    print(f"ROC curve saved to {roc_path}")

    # Score distribution histogram — visually shows how well normal and anomaly scores separate
    fig2, ax2 = plt.subplots()
    ax2.hist(scores_normal, bins=40, alpha=0.6, label="Normal", color="steelblue")   # alpha=0.6 makes bars semi-transparent so overlapping histograms are both visible
    ax2.hist(scores_anomaly, bins=40, alpha=0.6, label="Anomaly", color="tomato")
    ax2.axvline(threshold, color="black", linestyle="--", label=f"Threshold={threshold:.5f}")  # vertical line showing the decision boundary
    ax2.set_xlabel(score_label)
    ax2.set_ylabel("Count")
    ax2.set_title(f"Score Distribution — {ckpt['model'].upper()}")
    ax2.legend()
    fig2.tight_layout()
    hist_path = out_dir / "score_distribution.png"
    fig2.savefig(hist_path)
    print(f"Score histogram saved to {hist_path}")

    # Confusion matrix plot
    fig3, ax3 = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"]).plot(ax=ax3)  # renders the 2×2 matrix as a colour-coded grid
    ax3.set_title(f"Confusion Matrix — {ckpt['model'].upper()}")
    fig3.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig3.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the water anomaly detector.")
    parser.add_argument("--checkpoint", default="checkpoints/ae_best.pt")
    parser.add_argument("--csv", default="data/combined_data/pairs.csv")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=16,
                        help="Patch size for local anomaly scoring (default: 16)")
    parser.add_argument("--vertical-gamma", type=float, default=1.0,
                        help="Vertical weight decay: 0=uniform, 1=linear, 2=quadratic (default: 1.0)")
    parser.add_argument("--threshold-pct", type=int, default=20,
                        help="Percentile of normal scores used as threshold (default: 20). "
                             "Lower = more sensitive = higher recall, more false positives.")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
