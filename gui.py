from __future__ import annotations

import io
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageTk

from src.dataset import IMG_SIZE
from src.model import VAE, build_model

DISPLAY_SIZE = (400, 300)  # pixels for each panel in the GUI
DEFAULT_CKPT_CALM   = "checkpoints/ae_calm_best.pt"
DEFAULT_CKPT_CHOPPY = "checkpoints/ae_choppy_best.pt"
DEFAULT_CKPT_ALL    = "checkpoints/ae_all_best.pt"   # fallback if condition models missing
DEFAULT_PATCH = 16
DEFAULT_PCT = 20
DEFAULT_GAMMA = 1.0   # vertical weight decay (1=linear, 2=quadratic)

# Laplacian variance threshold for auto calm/choppy detection
_LAPLACIAN_THRESHOLD = 900.0


def _detect_condition(pil_img: Image.Image) -> str:
    """Estimate calm vs choppy from Laplacian variance of the bottom half."""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    grey = np.array(pil_img.convert("L").resize((128, 96)), dtype=float)
    water = grey[grey.shape[0] // 2:, :]
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    w = sliding_window_view(water, (3, 3))
    conv = (w * lap).sum(axis=(-2, -1))
    return "choppy" if float(np.var(conv)) > _LAPLACIAN_THRESHOLD else "calm"


# ── inference helpers ──────────────────────────────────────────────────────────

_preprocess = T.Compose([T.Resize(IMG_SIZE[::-1]), T.ToTensor()])


def _run(model: torch.nn.Module, pil_img: Image.Image, vertical_gamma: float = 1.0):
    """Returns (reconstruction PIL, error_map ndarray, patch_score float)."""
    x = _preprocess(pil_img.convert("RGB")).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        if isinstance(model, VAE):
            recon, _, _ = model(x)
        else:
            recon = model(x)

    # Reconstruction as PIL
    recon_np = recon.squeeze(0).permute(1, 2, 0).numpy()
    recon_pil = Image.fromarray((recon_np * 255).astype(np.uint8))

    # Per-pixel error map (H, W)
    pixel_err = F.mse_loss(recon, x, reduction="none").mean(dim=1).squeeze(0).numpy()

    # Concentration score with vertical weighting:
    # bottom patches (close water) get full weight, top (distant horizon) near-zero.
    P = DEFAULT_PATCH
    H, W = pixel_err.shape
    H_trim, W_trim = (H // P) * P, (W // P) * P
    err_t = torch.tensor(pixel_err[:H_trim, :W_trim])
    patches = err_t.unfold(0, P, P).unfold(1, P, P)   # (nH, nW, P, P)
    nH = patches.shape[0]
    patch_err = patches.flatten(2).mean(dim=-1)        # (nH, nW)
    row_idx = torch.arange(nH, dtype=torch.float32)
    weights = ((row_idx / max(nH - 1, 1)) ** vertical_gamma).unsqueeze(1)  # (nH, 1)
    weighted = (patch_err * weights).flatten()
    score = torch.quantile(weighted, 0.95).item()

    return recon_pil, pixel_err, score


def _to_heatmap(error_map: np.ndarray) -> Image.Image:
    normed = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
    rgba = cm.hot_r(normed)
    return Image.fromarray((rgba[:, :, :3] * 255).astype(np.uint8))


def _pil_to_tk(pil_img: Image.Image) -> ImageTk.PhotoImage:
    return ImageTk.PhotoImage(pil_img.resize(DISPLAY_SIZE, Image.LANCZOS))


# ── GUI ────────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Water Surface Anomaly Detector")
        self.resizable(False, False)

        self._models: dict[str, torch.nn.Module] = {}  # "calm", "choppy", or "all"
        self._threshold = None
        self._tk_imgs = []

        self._build_controls()
        self._build_panels()
        self._build_verdict()

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_controls(self):
        frm = ttk.Frame(self, padding=8)
        frm.grid(row=0, column=0, sticky="ew")

        # Row 0: calm model
        ttk.Button(frm, text="Load Calm Model", command=lambda: self._load_model("calm")).grid(row=0, column=0, padx=4)
        self._ckpt_calm_var = tk.StringVar(value=DEFAULT_CKPT_CALM)
        ttk.Entry(frm, textvariable=self._ckpt_calm_var, width=36).grid(row=0, column=1, padx=4)

        # Row 0b: choppy model
        ttk.Button(frm, text="Load Choppy Model", command=lambda: self._load_model("choppy")).grid(row=0, column=2, padx=4)
        self._ckpt_choppy_var = tk.StringVar(value=DEFAULT_CKPT_CHOPPY)
        ttk.Entry(frm, textvariable=self._ckpt_choppy_var, width=36).grid(row=0, column=3, padx=4)

        # Row 1: image + analyze
        ttk.Button(frm, text="Browse Image", command=self._browse_image).grid(row=1, column=0, padx=4, pady=4)
        self._img_var = tk.StringVar(value="")
        ttk.Entry(frm, textvariable=self._img_var, width=40).grid(row=1, column=1, padx=4)
        ttk.Button(frm, text="Analyze", command=self._analyze).grid(row=1, column=2, padx=4)

        # Row 2: settings
        ttk.Label(frm, text="Patch size:").grid(row=2, column=0, sticky="e")
        self._patch_var = tk.IntVar(value=DEFAULT_PATCH)
        ttk.Entry(frm, textvariable=self._patch_var, width=6).grid(row=2, column=1, sticky="w", padx=4)

        ttk.Label(frm, text="  Threshold pct of normal (or raw):").grid(row=2, column=1, sticky="e")
        self._pct_var = tk.StringVar(value=str(DEFAULT_PCT))
        ttk.Entry(frm, textvariable=self._pct_var, width=6).grid(row=2, column=2, sticky="w")

        # Row 3: ROI
        ttk.Label(frm, text="Ignore top % of image (sky/horizon):").grid(row=3, column=0, columnspan=2, sticky="e", pady=(4, 0))
        self._roi_var = tk.IntVar(value=40)
        ttk.Entry(frm, textvariable=self._roi_var, width=6).grid(row=3, column=2, sticky="w", pady=(4, 0))
        ttk.Label(frm, text="← tune so only water surface is analyzed", foreground="#888").grid(row=3, column=3, sticky="w", padx=4)

        # Row 4: condition + vertical gamma
        ttk.Label(frm, text="Condition:").grid(row=4, column=0, sticky="e", pady=(4, 0))
        self._condition_var = tk.StringVar(value="auto")
        ttk.Combobox(frm, textvariable=self._condition_var,
                     values=["auto", "calm", "choppy"], width=8,
                     state="readonly").grid(row=4, column=1, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(frm, text="  Vertical gamma:").grid(row=4, column=1, sticky="e", pady=(4, 0))
        self._gamma_var = tk.DoubleVar(value=DEFAULT_GAMMA)
        ttk.Entry(frm, textvariable=self._gamma_var, width=6).grid(row=4, column=2, sticky="w", pady=(4, 0))
        ttk.Label(frm, text="← 0=uniform, 1=linear, 2=quadratic", foreground="#888").grid(row=4, column=3, sticky="w", padx=4)

    def _build_panels(self):
        frm = ttk.Frame(self, padding=4)
        frm.grid(row=1, column=0)

        labels = ["Original", "Reconstruction", "Error Heatmap"]
        self._canvases = []
        for i, lbl in enumerate(labels):
            ttk.Label(frm, text=lbl, font=("", 10, "bold")).grid(row=0, column=i, pady=(0, 2))
            c = tk.Canvas(frm, width=DISPLAY_SIZE[0], height=DISPLAY_SIZE[1], bg="#1a1a2e")
            c.grid(row=1, column=i, padx=4)
            self._canvases.append(c)

    def _build_verdict(self):
        frm = ttk.Frame(self, padding=8)
        frm.grid(row=2, column=0, sticky="ew")

        self._score_var = tk.StringVar(value="Score: —   Threshold: —")
        ttk.Label(frm, textvariable=self._score_var, font=("", 10)).grid(row=0, column=0, sticky="w")

        self._verdict_var = tk.StringVar(value="")
        self._verdict_lbl = tk.Label(frm, textvariable=self._verdict_var,
                                     font=("", 16, "bold"), width=26)
        self._verdict_lbl.grid(row=1, column=0, pady=4)

    # ── actions ───────────────────────────────────────────────────────────────

    def _load_model(self, condition: str = "all"):
        var = self._ckpt_calm_var if condition == "calm" else self._ckpt_choppy_var
        path = var.get().strip()
        if not path or not Path(path).exists():
            path = filedialog.askopenfilename(
                title=f"Select {condition} checkpoint",
                filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
            )
            if not path:
                return
            var.set(path)

        try:
            ckpt = torch.load(path, map_location="cpu")
            model = build_model(ckpt["model"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            cond_key = ckpt.get("condition", condition)
            self._models[cond_key] = model
            self._recalc_threshold()
            messagebox.showinfo("Model loaded", f"{ckpt['model'].upper()} [{cond_key}] loaded.")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _recalc_threshold(self):
        """Compute threshold from test-normal scores if combined_data/pairs.csv exists."""
        pct_str = self._pct_var.get().strip()
        # If it looks like a raw float (contains a dot) use it directly
        if "." in pct_str:
            try:
                self._threshold = float(pct_str)
                return
            except ValueError:
                pass

        try:
            pct = int(pct_str)
        except ValueError:
            pct = DEFAULT_PCT

        # Try to compute from test-normal split
        csv = Path("data/combined_data/pairs.csv")
        if not csv.exists():
            csv = Path("paired_data/pairs.csv")
        active_model = next(iter(self._models.values()), None)
        if csv.exists() and active_model is not None:
            try:
                from src.dataset import WaterDataset
                from torch.utils.data import DataLoader
                ds = WaterDataset(csv_path=csv, split="test_normal")
                loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
                scores = []
                P = self._patch_var.get()
                gamma = self._gamma_var.get()
                active_model.eval()
                with torch.no_grad():
                    for imgs, _ in loader:
                        if isinstance(active_model, VAE):
                            recon, _, _ = active_model(imgs)
                        else:
                            recon = active_model(imgs)
                        pixel_err = F.mse_loss(recon, imgs, reduction="none").mean(dim=1)
                        H, W = pixel_err.shape[1], pixel_err.shape[2]
                        H_t, W_t = (H // P) * P, (W // P) * P
                        pe = pixel_err[:, :H_t, :W_t]
                        patches = pe.unfold(1, P, P).unfold(2, P, P)
                        nH = patches.shape[1]
                        patch_err = patches.flatten(3).mean(dim=-1)   # (B, nH, nW)
                        row_idx = torch.arange(nH, dtype=torch.float32)
                        weights = ((row_idx / max(nH - 1, 1)) ** gamma).view(1, nH, 1)
                        weighted = (patch_err * weights).flatten(1)
                        s = torch.quantile(weighted, 0.95, dim=1)
                        scores.extend(s.tolist())
                self._threshold = float(np.percentile(scores, pct))
                return
            except Exception:
                pass

        self._threshold = None  # will warn at analyze time

    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if path:
            self._img_var.set(path)

    def _analyze(self):
        if not self._models:
            # Auto-load whatever checkpoints exist
            for cond, path in [("calm", DEFAULT_CKPT_CALM), ("choppy", DEFAULT_CKPT_CHOPPY), ("all", DEFAULT_CKPT_ALL)]:
                if Path(path).exists():
                    if cond == "calm":
                        self._ckpt_calm_var.set(path)
                    elif cond == "choppy":
                        self._ckpt_choppy_var.set(path)
                    self._load_model(cond)
            if not self._models:
                messagebox.showwarning("No model", "Load at least one model checkpoint first.")
                return

        img_path = self._img_var.get().strip()
        if not img_path:
            messagebox.showwarning("No image", "Browse to an image first.")
            return

        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Error", f"Cannot open image:\n{exc}")
            return

        # Apply ROI crop — discard top N% (sky / horizon / distant shoreline)
        roi_top = max(0, min(90, self._roi_var.get()))
        if roi_top > 0:
            w, h = pil_img.size
            crop_y = int(h * roi_top / 100)
            pil_img = pil_img.crop((0, crop_y, w, h))

        # Pick model based on condition
        cond_choice = self._condition_var.get()
        if cond_choice == "auto":
            detected = _detect_condition(pil_img)
        else:
            detected = cond_choice
        model = self._models.get(detected) or next(iter(self._models.values()))

        gamma = self._gamma_var.get()
        try:
            recon_pil, error_map, score = _run(model, pil_img, vertical_gamma=gamma)
        except Exception as exc:
            messagebox.showerror("Inference error", str(exc))
            return

        # Recalc threshold in case pct field changed
        self._recalc_threshold()
        threshold = self._threshold

        # Display panels
        self._tk_imgs.clear()
        for canvas, img in zip(self._canvases, [pil_img, recon_pil, _to_heatmap(error_map)]):
            tk_img = _pil_to_tk(img)
            self._tk_imgs.append(tk_img)
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=tk_img)

        # Verdict
        if threshold is not None:
            thr_str = f"{threshold:.6f}"
            self._score_var.set(f"Score: {score:.6f}   Threshold: {thr_str}   Condition: {detected}")
            if score > threshold:
                self._verdict_var.set("⚠  OBSTACLE DETECTED")
                self._verdict_lbl.config(fg="#e63946", bg="#fff")
            else:
                self._verdict_var.set("✓  CLEAR")
                self._verdict_lbl.config(fg="#2a9d8f", bg="#fff")
        else:
            self._score_var.set(f"Score: {score:.6f}   Threshold: (not calibrated)")
            self._verdict_var.set(f"Score: {score:.6f}")
            self._verdict_lbl.config(fg="#333", bg="#fff")


def main():
    app = App()
    for cond, path in [("calm", DEFAULT_CKPT_CALM), ("choppy", DEFAULT_CKPT_CHOPPY), ("all", DEFAULT_CKPT_ALL)]:
        if Path(path).exists():
            if cond == "calm":
                app._ckpt_calm_var.set(path)
            elif cond == "choppy":
                app._ckpt_choppy_var.set(path)
            app._load_model(cond)
    app.mainloop()


if __name__ == "__main__":
    main()
