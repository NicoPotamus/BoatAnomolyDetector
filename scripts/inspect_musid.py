from __future__ import annotations

"""
Visual inspector for MU-SID dataset.
Page through thumbnails, click to mark bad images (obstacles/boats).
Saves rejected list to musid_rejected.txt on exit.
"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import kagglehub
from PIL import Image, ImageTk

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

THUMB = (192, 108)   # thumbnail size (16:9 crop)
COLS = 6
ROWS = 5
PAGE_SIZE = COLS * ROWS


def load_paths() -> list[Path]:
    root = Path(kagglehub.dataset_download(
        "umairatwork/manzoorumair-sea-image-dataset-musid"
    )) / "MU-SID" / "MU-SID"
    paths = sorted(root.glob("*.JPG")) + sorted(root.glob("*.jpg"))
    return paths


class Inspector(tk.Tk):
    def __init__(self, paths: list[Path]):
        super().__init__()
        self.title("MU-SID Inspector — click to mark bad")
        self.resizable(False, False)

        self.paths = paths
        self.page = 0
        self.rejected: set[str] = set()
        self._tk_imgs: list[ImageTk.PhotoImage] = []

        self._build_nav()
        self._build_grid()
        self._render()

    def _build_nav(self):
        bar = tk.Frame(self, pady=4)
        bar.grid(row=0, column=0)
        tk.Button(bar, text="◀ Prev", command=self._prev).grid(row=0, column=0, padx=8)
        self._page_lbl = tk.Label(bar, text="", font=("", 11))
        self._page_lbl.grid(row=0, column=1, padx=16)
        tk.Button(bar, text="Next ▶", command=self._next).grid(row=0, column=2, padx=8)
        tk.Button(bar, text="Save & Quit", command=self._save_quit,
                  bg="#e63946", fg="white", font=("", 10, "bold")).grid(row=0, column=3, padx=16)
        tk.Label(bar, text="Click image to toggle bad (red border)", fg="#555").grid(row=0, column=4, padx=8)

    def _build_grid(self):
        self._frames: list[tk.Frame] = []
        self._labels: list[tk.Label] = []
        grid = tk.Frame(self)
        grid.grid(row=1, column=0, padx=4, pady=4)
        for i in range(PAGE_SIZE):
            r, c = divmod(i, COLS)
            outer = tk.Frame(grid, bd=3, relief="flat", bg="#222")
            outer.grid(row=r, column=c, padx=2, pady=2)
            lbl = tk.Label(outer, bg="#222", cursor="hand2")
            lbl.pack()
            idx = i  # capture
            lbl.bind("<Button-1>", lambda e, n=idx: self._toggle(n))
            self._frames.append(outer)
            self._labels.append(lbl)

    def _render(self):
        total_pages = (len(self.paths) + PAGE_SIZE - 1) // PAGE_SIZE
        self._page_lbl.config(
            text=f"Page {self.page + 1} / {total_pages}   |   {len(self.rejected)} marked bad"
        )
        self._tk_imgs.clear()
        start = self.page * PAGE_SIZE

        for i in range(PAGE_SIZE):
            lbl = self._labels[i]
            frame = self._frames[i]
            idx = start + i
            if idx >= len(self.paths):
                lbl.config(image="", width=THUMB[0], height=THUMB[1])
                frame.config(bg="#111", relief="flat")
                lbl.config(bg="#111")
                continue

            p = self.paths[idx]
            img = Image.open(p).convert("RGB")
            img.thumbnail(THUMB, Image.LANCZOS)
            # Pad to exact THUMB size
            thumb = Image.new("RGB", THUMB, (30, 30, 30))
            thumb.paste(img, ((THUMB[0] - img.width) // 2, (THUMB[1] - img.height) // 2))
            tk_img = ImageTk.PhotoImage(thumb)
            self._tk_imgs.append(tk_img)

            is_bad = str(p) in self.rejected
            frame.config(bg="#e63946" if is_bad else "#222", relief="solid" if is_bad else "flat")
            lbl.config(image=tk_img, bg="#e63946" if is_bad else "#222")

    def _toggle(self, slot: int):
        idx = self.page * PAGE_SIZE + slot
        if idx >= len(self.paths):
            return
        key = str(self.paths[idx])
        if key in self.rejected:
            self.rejected.discard(key)
        else:
            self.rejected.add(key)
        self._render()

    def _prev(self):
        if self.page > 0:
            self.page -= 1
            self._render()

    def _next(self):
        total_pages = (len(self.paths) + PAGE_SIZE - 1) // PAGE_SIZE
        if self.page < total_pages - 1:
            self.page += 1
            self._render()

    def _save_quit(self):
        out = _PROJECT_ROOT / "data" / "musid_rejected.txt"
        out.write_text("\n".join(sorted(self.rejected)), encoding="utf-8")
        messagebox.showinfo("Saved", f"{len(self.rejected)} images marked bad.\nSaved to {out}")
        self.destroy()


def main():
    print("Loading image paths...")
    paths = load_paths()
    print(f"Found {len(paths)} images. Launching inspector...")
    app = Inspector(paths)
    app.mainloop()
    print("Done. Check musid_rejected.txt for the list of bad images.")


if __name__ == "__main__":
    main()
