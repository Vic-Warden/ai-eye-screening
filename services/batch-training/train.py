"""Train the diabetic retinopathy grading model (EfficientNet-B0, 5 classes).

Runs locally (Apple Silicon GPU via MPS, CUDA or CPU).
Output: model weights loadable by services/inference-api + a metrics report.

Usage (from repo root):
    python services/batch-training/train.py --epochs 10
"""
import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

DATASET_ID = "bumbledeep/aptos"   # APTOS 2019 mirror, 3,662 images at 224x224, MIT license
LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
URGENT_GRADE = 3
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Must match inference-api preprocessing at eval time
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class FundusDataset(Dataset):
    def __init__(self, hf_data, indices: list[int], transform) -> None:
        self.data, self.indices, self.transform = hf_data, indices, transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        row = self.data[self.indices[i]]
        return self.transform(row["image"].convert("RGB")), row["label_code"]


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def stratified_split(labels: list[int], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    train, val = [], []
    for grade in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == grade]
        rng.shuffle(idx)
        cut = max(1, round(len(idx) * val_ratio))
        val += idx[:cut]
        train += idx[cut:]
    return train, val


def build_model(pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.efficientnet_b0(weights=weights)
    # Same head as inference-api: classifier[1] -> 5 classes
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(LABELS))
    return net


def quadratic_kappa(y_true: np.ndarray, y_pred: np.ndarray, n: int = 5) -> float:
    """Quadratic weighted kappa, the official APTOS metric."""
    observed = np.zeros((n, n))
    for t, p in zip(y_true, y_pred):
        observed[t, p] += 1
    weights = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / max(observed.sum(), 1)
    denom = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / denom) if denom else 0.0


def evaluate(net: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    net.eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for x, y in loader:
            y_pred += net(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()
    t, p = np.array(y_true), np.array(y_pred)
    urgent_t, urgent_p = t >= URGENT_GRADE, p >= URGENT_GRADE
    return {
        "accuracy": float((t == p).mean()),
        "kappa": quadratic_kappa(t, p),
        # Screening KPIs: catch urgent cases (sensitivity) without flooding doctors (specificity)
        "urgent_sensitivity": float((urgent_p & urgent_t).sum() / max(urgent_t.sum(), 1)),
        "urgent_specificity": float((~urgent_p & ~urgent_t).sum() / max((~urgent_t).sum(), 1)),
        "confusion_matrix": [[int(((t == i) & (p == j)).sum()) for j in range(5)] for i in range(5)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("models/model.pt"))
    parser.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet weights (offline tests)")
    parser.add_argument("--limit", type=int, default=0, help="Use only N images (quick smoke test)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    print(f"Loading {DATASET_ID} (first run downloads ~250 MB)...")
    data = load_dataset(DATASET_ID, split="train")
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    labels = list(data["label_code"])
    counts = Counter(labels)
    print(f"{len(data)} images, per grade: {dict(sorted(counts.items()))}")

    train_idx, val_idx = stratified_split(labels, args.val_ratio, args.seed)
    train_loader = DataLoader(FundusDataset(data, train_idx, TRAIN_TF), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FundusDataset(data, val_idx, EVAL_TF), batch_size=args.batch_size)
    print(f"Train: {len(train_idx)}  Validation: {len(val_idx)}")

    net = build_model(pretrained=not args.no_pretrained).to(device)

    # Class weights: rare severe grades count more, so the model does not ignore them
    train_counts = Counter(labels[i] for i in train_idx)
    weights = torch.tensor([len(train_idx) / (5 * max(train_counts.get(g, 0), 1)) for g in range(5)])
    criterion = nn.CrossEntropyLoss(weight=weights.float().to(device))
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        net.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        metrics = evaluate(net, val_loader, device)
        metrics["epoch"], metrics["train_loss"] = epoch, running / max(seen, 1)
        history.append({k: v for k, v in metrics.items() if k != "confusion_matrix"})
        print(
            f"Epoch {epoch:>2}/{args.epochs}  loss {metrics['train_loss']:.3f}  "
            f"acc {metrics['accuracy']:.3f}  kappa {metrics['kappa']:.3f}  "
            f"urgent sens {metrics['urgent_sensitivity']:.3f}  spec {metrics['urgent_specificity']:.3f}"
        )

        # Keep the epoch with the best kappa
        if best is None or metrics["kappa"] > best["kappa"]:
            best = metrics
            torch.save(net.state_dict(), args.out)

    report = {
        "dataset": DATASET_ID,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "epochs": args.epochs,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "duration_s": round(time.time() - start, 1),
        "best": best,
        "history": history,
    }
    metrics_path = args.out.with_name("metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2))

    print(f"\nBest epoch {best['epoch']}: kappa {best['kappa']:.3f}, accuracy {best['accuracy']:.3f}, "
          f"urgent sensitivity {best['urgent_sensitivity']:.3f}")
    print(f"Saved {args.out} and {metrics_path}")


if __name__ == "__main__":
    main()
