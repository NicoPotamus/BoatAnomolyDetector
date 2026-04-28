from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split

from .dataset import WaterDataset
from .model import build_model


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # use GPU if available, otherwise fall back to CPU
    print(f"Device: {device}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)  # create the output folder if it doesn't exist yet (parents=True creates any missing parent folders too)

    condition = args.condition if args.condition != "all" else None  # WaterDataset expects None to mean "no filter", not the string "all"
    full_train = WaterDataset(
        csv_path=args.csv,
        base_dir=args.base_dir,
        split="train",
        condition=condition,
    )
    val_size = max(1, int(len(full_train) * 0.1))  # reserve 10% for validation; max(1, ...) guarantees at least one sample
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(full_train, [train_size, val_size])  # randomly split the dataset into train and val subsets

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)   # shuffle=True randomises order each epoch
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)      # no shuffle for val — order doesn't matter

    model = build_model(args.model).to(device)  # .to(device) moves all model weights to GPU memory if using CUDA
    total_params = sum(p.numel() for p in model.parameters())  # count every learnable number in the model
    cond_label = args.condition if args.condition != "all" else "all conditions"
    print(f"Model: {args.model.upper()}  |  Condition: {cond_label}  |  Parameters: {total_params:,}")  # :, formats large numbers with commas
    print(f"Train: {train_size} images  |  Val: {val_size} images")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # Adam adjusts each weight's learning rate individually — generally better than plain SGD
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5  # if val loss doesn't improve for 5 epochs, halve the learning rate
    )

    best_val = float("inf")   # initialise to infinity so the first real val loss will always be an improvement
    train_losses, val_losses = [], []

    for epoch in range(1, args.epochs + 1):
        model.train()   # tells PyTorch we're in training mode — enables dropout, batch norm updates, etc.
        running = 0.0
        for imgs, _ in train_loader:  # _ discards the labels — the autoencoder only needs the images
            imgs = imgs.to(device)
            optimizer.zero_grad()    # clear gradients from the previous batch, otherwise they accumulate
            loss = model.loss(imgs)
            loss.backward()          # compute gradients of the loss with respect to every model parameter
            optimizer.step()         # update all weights one step in the direction that reduces loss
            running += loss.item() * len(imgs)  # .item() extracts the scalar value from the tensor; multiply to un-average the batch loss
        train_loss = running / train_size  # divide total accumulated loss by dataset size to get mean loss per image

        model.eval()   # switches off training-only behaviour (dropout, etc.)
        running_val = 0.0
        with torch.no_grad():  # disable gradient tracking during validation — saves memory and speeds things up
            for imgs, _ in val_loader:
                imgs = imgs.to(device)
                running_val += model.loss(imgs).item() * len(imgs)
        val_loss = running_val / val_size

        scheduler.step(val_loss)                      # pass current val loss to the scheduler so it can decide whether to reduce lr
        current_lr = optimizer.param_groups[0]["lr"]  # read back the current learning rate (may have just been reduced)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch:3d}/{args.epochs}  train={train_loss:.6f}  val={val_loss:.6f}  lr={current_lr:.2e}")  # :3d pads epoch number; :.2e is scientific notation

        if val_loss < best_val:
            best_val = val_loss
            ckpt = out_dir / f"{args.model}_{args.condition}_best.pt"
            torch.save({
                "model": args.model,
                "condition": args.condition,
                "state_dict": model.state_dict(),  # state_dict is a dict of all learned weights — this is what gets saved to disk
            }, ckpt)

    ckpt_name = f"{args.model}_{args.condition}_best.pt"
    print(f"\nBest val loss: {best_val:.6f}  →  {out_dir}/{ckpt_name}")

    fig, ax = plt.subplots()  # create a new figure and a set of axes to draw on
    ax.plot(train_losses, label="train")
    ax.plot(val_losses, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{args.model.upper()} [{args.condition}] training loss")
    ax.legend()
    fig.tight_layout()   # automatically adjusts spacing so labels don't overlap
    plot_path = out_dir / f"{args.model}_{args.condition}_loss.png"
    fig.savefig(plot_path)
    print(f"Loss curve saved to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the water anomaly detector.")
    parser.add_argument("--model", choices=["ae", "vae"], default="ae")
    parser.add_argument("--condition", choices=["calm", "choppy", "all"], default="all",
                        help="Train on calm, choppy, or all images (default: all)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--csv", default="data/combined_data/pairs.csv")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--out", default="checkpoints")
    args = parser.parse_args()  # reads sys.argv and returns an object where each argument is an attribute (e.g. args.lr)
    train(args)


if __name__ == "__main__":
    main()
