import argparse
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from tqdm import tqdm



# Experiment configuration
parser = argparse.ArgumentParser()

parser.add_argument(
    "--experiment",
    choices=["baseline", "scratch", "weighted", "simple"],
    default="baseline"
)

parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--version", type=str, default="original")
parser.add_argument("--patience", type=int, default=0)
parser.add_argument("--min-delta", type=float, default=0.0001)
parser.add_argument("--augment", action="store_true")
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--weight-decay", type=float, default=0.01)
parser.add_argument("--scheduler", action="store_true")
parser.add_argument("--weight-power", type=float, default=1.0)

args = parser.parse_args()
# Fixed dataset split seed for all experiments
SPLIT_SEED = 42

# GPU configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproducibility
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

# Display experiment settings
print("Experiment:", args.experiment)
print("Version:", args.version)
print("Early stopping patience:", args.patience)
print("Minimum AUC improvement:", args.min_delta)
print("Data augmentation:", args.augment)
print("Dropout:", args.dropout)
print("Weight decay:", args.weight_decay)
print("Learning rate scheduler:", args.scheduler)
print("Class weight power:", args.weight_power)
print("Device:", device)
print("Epochs:", args.epochs)
print("Batch size:", args.batch_size)
print("Learning rate:", args.lr)
print("Training seed:", args.seed)
print("Dataset split seed:", SPLIT_SEED)
print("Pilot mode:", args.pilot)




# Load dataset
print("\nLoading dataset...")

ds = load_dataset("chehablab/NIHChestXR", split="train")

# Use a smaller dataset for pilot testing
if args.pilot:
    ds = ds.select(range(3000))

print("Total images:", len(ds))

# Patient-level splitting
pids = np.array(ds["patient_id"])
indices = np.arange(len(ds))

# First split: 80% development, 20% testing
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SPLIT_SEED
)

dev_idx, test_idx = next(
    gss.split(indices, groups=pids)
)

# Second split: 70% training, 10% validation
gss_val = GroupShuffleSplit(
    n_splits=1,
    test_size=0.125,
    random_state=SPLIT_SEED
)

train_relative, val_relative = next(
    gss_val.split(dev_idx, groups=pids[dev_idx])
)

train_idx = dev_idx[train_relative]
val_idx = dev_idx[val_relative]

# Verify that patients do not overlap
train_patients = set(pids[train_idx])
val_patients = set(pids[val_idx])
test_patients = set(pids[test_idx])

assert train_patients.isdisjoint(val_patients)
assert train_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)

# Display dataset split information
print("\nDataset splits:")
print("Training images:", len(train_idx))
print("Validation images:", len(val_idx))
print("Testing images:", len(test_idx))

print("\nPatient counts:")
print("Training patients:", len(train_patients))
print("Validation patients:", len(val_patients))
print("Testing patients:", len(test_patients))

print("\nPatient overlap: None")




# Disease names in dataset label order
disease_names = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural Thickening",
    "Hernia"
]

# Count positive cases in the training dataset
train_labels = ds.select(train_idx)["labels"]

positive_counts = np.zeros(14, dtype=np.int64)

for labels in train_labels:
    for label in set(labels):
        if label > 0:
            positive_counts[label - 1] += 1

# Calculate negative cases
negative_counts = len(train_idx) - positive_counts

# Calculate positive class weights
weights = np.divide(
    negative_counts,
    positive_counts,
    out=np.ones(14, dtype=np.float64),
    where=positive_counts > 0
)

# Adjust class weighting strength
weights = np.power(weights, args.weight_power)

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)

# Display disease distribution
distribution = pd.DataFrame({
    "Disease": disease_names,
    "Positive": positive_counts,
    "Negative": negative_counts,
    "Prevalence (%)": positive_counts / len(train_idx) * 100,
    "Weight": weights
})

print("\nTraining disease distribution:")
print(distribution.round(3).to_string(index=False))

# Identify the five rarest diseases
rare_indices = np.argsort(positive_counts)[:5]

print("\nFive rarest diseases:")
for idx in rare_indices:
    print(disease_names[idx], "-", positive_counts[idx], "cases")

if np.any(positive_counts == 0):
    print("WARNING: Some diseases have no positive training examples.")



# Count disease occurrences in validation and test sets
def count_diseases(indices):
    counts = np.zeros(14, dtype=np.int64)

    for labels in ds.select(indices)["labels"]:
        for label in set(labels):
            if label > 0:
                counts[label - 1] += 1

    return counts


val_counts = count_diseases(val_idx)
test_counts = count_diseases(test_idx)

# Compare disease distribution across all splits
split_distribution = pd.DataFrame({
    "Disease": disease_names,
    "Training": positive_counts,
    "Validation": val_counts,
    "Testing": test_counts
})

print("\nDisease distribution across all splits:")
print(split_distribution.to_string(index=False))

# Verify that AUC can be calculated
for name, counts, total in [
    ("Validation", val_counts, len(val_idx)),
    ("Testing", test_counts, len(test_idx))
]:
    invalid = (counts == 0) | (counts == total)

    if np.any(invalid):
        print(f"\nWARNING: {name} has invalid AUC classes:")

        for i in np.where(invalid)[0]:
            print(disease_names[i])
    else:
        print(f"\n{name}: All 14 diseases have valid AUC classes.")




# Standard image preprocessing
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Training image augmentation
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomAffine(
        degrees=7,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
]) if args.augment else tf

# Prepare images and labels
def prep(batch, transform=tf):
    x = torch.stack([
        transform(im.convert("RGB")) for im in batch["image"]
    ])

    y = torch.zeros(len(x), 14)

    for i, labs in enumerate(batch["labels"]):
        for label in labs:
            if label > 0:
                y[i, label - 1] = 1

    return {"x": x, "y": y}

# Prepare training images
def prep_train(batch):
    return prep(batch, transform=train_tf)


# Combine individual samples into batches
def collate(items):
    return {
        "x": torch.stack([i["x"] for i in items]),
        "y": torch.stack([i["y"] for i in items])
    }


# Create datasets
train_ds = ds.select(train_idx).with_transform(prep_train)
val_ds = ds.select(val_idx).with_transform(prep)
test_ds = ds.select(test_idx).with_transform(prep)

# Create DataLoaders
train_dl = DataLoader(
    train_ds,
    batch_size=args.batch_size,
    shuffle=True,
    collate_fn=collate,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

val_dl = DataLoader(
    val_ds,
    batch_size=args.batch_size,
    shuffle=False,
    collate_fn=collate,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

test_dl = DataLoader(
    test_ds,
    batch_size=args.batch_size,
    shuffle=False,
    collate_fn=collate,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

# Verify DataLoaders
print("\nDataLoaders ready:")
print("Training batches:", len(train_dl))
print("Validation batches:", len(val_dl))
print("Testing batches:", len(test_dl))

# Test one batch
sample = next(iter(train_dl))

print("\nSample batch:")
print("Image shape:", sample["x"].shape)
print("Label shape:", sample["y"].shape)



# Simple CNN baseline architecture
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(128, 14)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# Configure model
if args.experiment == "simple":
    model = SimpleCNN()
    print("\nModel: Simple CNN")

elif args.experiment == "scratch":
    model = models.densenet121(weights=None)
    print("\nModel: DenseNet-121 from scratch")

else:
    model = models.densenet121(
        weights=models.DenseNet121_Weights.IMAGENET1K_V1
    )
    print("\nModel: Pretrained DenseNet-121")

# Configure classification layer
in_features = model.classifier.in_features

if args.dropout > 0:
    model.classifier = nn.Sequential(
        nn.Dropout(p=args.dropout),
        nn.Linear(in_features, 14)
    )
else:
    model.classifier = nn.Linear(in_features, 14)

model.to(device)

# Configure loss function
if args.experiment == "weighted":
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=class_weights
    )
    print("Loss function: Class-weighted BCE")
else:
    loss_fn = nn.BCEWithLogitsLoss()
    print("Loss function: Standard BCE")

# Configure optimizer
opt = torch.optim.AdamW(
    model.parameters(),
    lr=args.lr,
    weight_decay=args.weight_decay
)

# Configure learning rate scheduler
scheduler = None

if args.scheduler:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=1,
        threshold=0.0001,
        threshold_mode="abs",
        min_lr=1e-6
    )

# Count model parameters
total_params = sum(p.numel() for p in model.parameters())

print("Optimizer: AdamW")
print(f"Total parameters: {total_params:,}")

# Test model with one batch
model.eval()

with torch.no_grad():
    outputs = model(sample["x"].to(device))
    test_loss = loss_fn(outputs, sample["y"].to(device))

print("\nModel verification:")
print("Output shape:", outputs.shape)
print("Sample loss:", test_loss.item())





# Evaluate model performance
def evaluate(model, loader, save_predictions=False):
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            # Model predictions
            logits = model(x)

            # Calculate evaluation loss
            loss = loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)

            # Convert logits into probabilities
            probs = torch.sigmoid(logits)

            all_probs.append(probs.cpu())
            all_labels.append(y.cpu())

    # Combine predictions and actual labels
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()

    # Calculate AUC for each disease
    auc_scores = np.full(14, np.nan)

    for k in range(14):
        if len(np.unique(labels[:, k])) == 2:
            auc_scores[k] = roc_auc_score(
                labels[:, k],
                probs[:, k]
            )

    # Calculate overall metrics
    mean_auc = np.nanmean(auc_scores)
    rare_auc = np.nanmean(auc_scores[rare_indices])
    avg_loss = total_loss / len(loader.dataset)

    if save_predictions:
        return avg_loss, mean_auc, rare_auc, auc_scores, probs, labels

    return avg_loss, mean_auc, rare_auc, auc_scores


# Create experiment output directories
run_name = f"{args.experiment}_seed{args.seed}"

if args.version != "original":
    run_name += f"_{args.version}"

if args.pilot:
    run_name += "_pilot"

checkpoint_dir = Path("checkpoints") / run_name
results_dir = Path("results") / run_name

if not args.resume:
    if checkpoint_dir.exists() or results_dir.exists():
        raise FileExistsError(
            f"Run '{run_name}' already exists. "
            "Use --resume or choose a new --version."
        )

checkpoint_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

# Training configuration
best_auc = -float("inf")
early_stop_best = -float("inf")
epochs_without_improvement = 0

history = []
start_time = time.time()

# Mixed-precision training
use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# Resume training from a saved checkpoint
start_epoch = 0

if args.resume:
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    history_path = results_dir / "training_history.csv"

    if not latest_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {latest_path}"
        )

    checkpoint = torch.load(
        latest_path,
        map_location=device,
        weights_only=False
    )

    # Verify training configuration
    checkpoint["config"].setdefault("version", "original")
    checkpoint["config"].setdefault("patience", 0)
    checkpoint["config"].setdefault("min_delta", 0.0001)
    checkpoint["config"].setdefault("augment", False)
    checkpoint["config"].setdefault("dropout", 0.0)
    checkpoint["config"].setdefault("weight_decay", 0.01)
    checkpoint["config"].setdefault("scheduler", False)
    checkpoint["config"].setdefault("weight_power", 1.0)

    for key in [
        "experiment", "seed", "batch_size", "lr",
        "pilot", "version", "patience", "min_delta",
        "augment", "dropout", "weight_decay", "scheduler",
        "weight_power"
    ]:
        if checkpoint["config"][key] != getattr(args, key):
            raise ValueError(f"Checkpoint configuration mismatch: {key}")

    # Restore training state
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        if checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(
                checkpoint["scheduler"]
            )

    scaler.load_state_dict(checkpoint["scaler"])

    start_epoch = checkpoint["epoch"]
    early_stop_best = checkpoint.get(
        "early_stop_best", -float("inf")
    )

    epochs_without_improvement = checkpoint.get(
        "epochs_without_improvement", 0
    )

    # Restore best validation AUC
    best_checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=False
    )

    best_auc = best_checkpoint["val_auc"]

    # Restore training history
    if history_path.exists():
        previous_history = pd.read_csv(history_path)
        previous_history = previous_history[
            previous_history["Epoch"] <= start_epoch
        ]
        history = previous_history.to_dict("records")

    print(f"\nResuming from completed epoch {start_epoch}")
    print(f"Best previous validation AUC: {best_auc:.4f}")

print("\nStarting training...")

current_lr = opt.param_groups[0]["lr"]

for epoch in range(start_epoch, args.epochs):
    if (
        args.patience > 0
        and epochs_without_improvement >= args.patience
    ):
        print("Early stopping already reached.")
        break

    epoch_start = time.time()

    model.train()
    running_loss = 0.0
    samples_seen = 0

    progress = tqdm(
        train_dl,
        desc=f"Epoch {epoch + 1}/{args.epochs}",
        unit="batch"
    )

    for batch in progress:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)

        # Forward pass
        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):
            logits = model(x)
            loss = loss_fn(logits, y)

        # Backpropagation
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        # Track training loss
        running_loss += loss.item() * x.size(0)
        samples_seen += x.size(0)

        progress.set_postfix(
            loss=f"{running_loss / samples_seen:.4f}"
        )

    train_loss = running_loss / samples_seen

    # Validation
    val_loss, val_auc, rare_auc, auc_scores = evaluate(
        model, val_dl
    )

    # Update learning rate
    previous_lr = opt.param_groups[0]["lr"]

    if scheduler is not None:
        scheduler.step(val_auc)

    current_lr = opt.param_groups[0]["lr"]

    if current_lr < previous_lr:
        print(
            f"Learning rate reduced: "
            f"{previous_lr:.8f} -> {current_lr:.8f}"
        )

    epoch_time = time.time() - epoch_start
    elapsed = time.time() - start_time

    completed_epochs = epoch - start_epoch + 1

    remaining = (
        elapsed / completed_epochs
    ) * (args.epochs - epoch - 1)

    # Save training history
    record = {
        "Epoch": epoch + 1,
        "Training Loss": train_loss,
        "Validation Loss": val_loss,
        "Mean AUC": val_auc,
        "Rare AUC": rare_auc,
        "Learning Rate": current_lr,
        "Epoch Time (s)": epoch_time
    }

    for name, score in zip(disease_names, auc_scores):
        record[name] = score

    history.append(record)

    pd.DataFrame(history).to_csv(
        results_dir / "training_history.csv",
        index=False
    )

    # Display epoch results
    print(f"\nEpoch {epoch + 1}/{args.epochs}")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Mean AUC: {val_auc:.4f}")
    print(f"Rare disease AUC: {rare_auc:.4f}")
    print(f"Learning rate: {current_lr:.8f}")
    print(f"Epoch time: {epoch_time / 60:.2f} minutes")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print(f"Estimated remaining: {remaining / 60:.2f} minutes")


    # Track improvement for early stopping
    if val_auc > early_stop_best + args.min_delta:
        early_stop_best = val_auc
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if args.patience > 0:
        print(
            f"Early stopping counter: "
            f"{epochs_without_improvement}/{args.patience}"
        )


    # Prepare checkpoint
    checkpoint = {
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
                "scheduler": (
            scheduler.state_dict()
            if scheduler is not None else None
        ),
        "scaler": scaler.state_dict(),
        "val_auc": val_auc,
        "rare_auc": rare_auc,
        "early_stop_best": early_stop_best,
        "epochs_without_improvement": epochs_without_improvement,
        "config": vars(args)
    }

    # Save latest checkpoint
    torch.save(
        checkpoint,
        checkpoint_dir / "latest.pt"
    )

    # Save best-performing model
    if val_auc > best_auc:
        best_auc = val_auc

        torch.save(
            checkpoint,
            checkpoint_dir / "best.pt"
        )

        print("New best model saved!")
    # Stop training if validation AUC stops improving
    if (
        args.patience > 0
        and epochs_without_improvement >= args.patience
    ):
        print(f"\nEarly stopping triggered at epoch {epoch + 1}")
        break

print("\nTraining complete.")
print(f"Best validation AUC: {best_auc:.4f}")
print(f"Total time: {(time.time() - start_time) / 60:.2f} minutes")



# Load best-performing checkpoint
print("\nLoading best model for final evaluation...")

checkpoint = torch.load(
    checkpoint_dir / "best.pt",
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model"])

print("Best epoch:", checkpoint["epoch"])

# Evaluate on held-out test dataset
(
    test_loss,
    test_auc,
    test_rare_auc,
    test_scores,
    test_probs,
    test_labels
) = evaluate(
    model, test_dl, save_predictions=True
)

# Display final results
print("\nFinal test results:")
print(f"Test loss: {test_loss:.4f}")
print(f"Mean test AUC: {test_auc:.4f}")
print(f"Rare disease AUC: {test_rare_auc:.4f}")

# Save individual disease results
test_results = pd.DataFrame({
    "Disease": disease_names,
    "Training Positive Cases": positive_counts,
    "Class Weight": weights,
    "Rare Disease": [
        i in rare_indices for i in range(14)
    ],
    "Test AUC": test_scores
})

test_results.to_csv(
    results_dir / "test_results.csv",
    index=False
)

# Save overall experiment results
summary = pd.DataFrame([{
    "Experiment": args.experiment,
    "Version": args.version,
    "Seed": args.seed,
    "Split Seed": SPLIT_SEED,
    "Maximum Epochs": args.epochs,
    "Epochs": len(history),
    "Patience": args.patience,
    "Minimum Delta": args.min_delta,
    "Augmentation": args.augment,
    "Dropout": args.dropout,
    "Weight Decay": args.weight_decay,
    "Scheduler": args.scheduler,
    "Class Weight Power": args.weight_power,
    "Final Learning Rate": current_lr,
    "Best Epoch": checkpoint["epoch"],
    "Best Validation AUC": checkpoint["val_auc"],
    "Mean Test AUC": test_auc,
    "Rare Disease Test AUC": test_rare_auc,
    "Test Loss": test_loss,
    "Pilot": args.pilot
}])

summary.to_csv(
    results_dir / "summary.csv",
    index=False
)

# Save training disease distribution
distribution.to_csv(
    results_dir / "disease_distribution.csv",
    index=False
)

print("\nIndividual disease results:")
print(test_results.round(4).to_string(index=False))

print("\nResults saved to:", results_dir)



# Save individual test predictions
np.savez_compressed(
    results_dir / "test_predictions.npz",
    probabilities=test_probs,
    labels=test_labels,
    patient_ids=pids[test_idx].astype(str),
    image_indices=test_idx,
    disease_names=np.array(disease_names)
)

print("Test predictions saved successfully.")