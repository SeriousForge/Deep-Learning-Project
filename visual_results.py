import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve, auc


# Configure output directories
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Configure completed experiments
experiments = {
    "Pretrained BCE": "baseline_seed42",
    "From Scratch": "scratch_seed42",
    "Weighted BCE": "weighted_seed42",
    "Improved BCE": "baseline_seed42_improved",
    "Improved Weighted BCE": "weighted_seed42_improved",
    "Simple CNN": "simple_seed42_full"
}

# Consistent colors across all figures
colors = [
    "steelblue",
    "darkorange",
    "seagreen",
    "mediumpurple",
    "firebrick",
    "slategray"
]

# Load individual disease results
test_results = {
    method: pd.read_csv(
        RESULTS_DIR / folder / "test_results.csv"
    )
    for method, folder in experiments.items()
}

# Load training histories
histories = {
    method: pd.read_csv(
        RESULTS_DIR / folder / "training_history.csv"
    )
    for method, folder in experiments.items()
}


# Configure graph appearance
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12
})

# Figure 1: Training disease distribution
distribution = pd.read_csv(
    RESULTS_DIR / "baseline_seed42" / "disease_distribution.csv"
)

distribution = distribution.sort_values("Positive", ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    distribution["Disease"],
    distribution["Positive"],
    color="steelblue"
)

ax.set_title("Disease Distribution in the Training Dataset")
ax.set_xlabel("Number of Positive Images")
ax.set_ylabel("Disease")

# Display the number of cases next to each bar
for i, count in enumerate(distribution["Positive"]):
    ax.text(count + 100, i, f"{count:,}", va="center")

ax.set_xlim(0, distribution["Positive"].max() * 1.15)
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "disease_distribution.png")
plt.close()

print("Figure 1 saved: disease_distribution.png")


# Figure 2: Training and validation loss
history = pd.read_csv(
    RESULTS_DIR / "baseline_seed42" / "training_history.csv"
)

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    history["Epoch"],
    history["Training Loss"],
    label="Training Loss",
    color="steelblue",
    marker="o"
)

ax.plot(
    history["Epoch"],
    history["Validation Loss"],
    label="Validation Loss",
    color="darkorange",
    marker="o"
)

ax.set_title("Baseline Model: Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_xticks(history["Epoch"])
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "baseline_loss.png")
plt.close()

print("Figure 2 saved: baseline_loss.png")



# Figure 3: Baseline validation AUC
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    history["Epoch"],
    history["Mean AUC"],
    label="Mean Validation AUC",
    color="steelblue",
    marker="o"
)

ax.plot(
    history["Epoch"],
    history["Rare AUC"],
    label="Rare Disease Validation AUC",
    color="darkorange",
    marker="o"
)

# Identify the best epoch based on mean validation AUC
best_idx = history["Mean AUC"].idxmax()
best_epoch = history.loc[best_idx, "Epoch"]
best_auc = history.loc[best_idx, "Mean AUC"]

ax.axvline(
    x=best_epoch,
    color="green",
    linestyle="--",
    label=f"Best Epoch ({best_epoch})"
)

ax.scatter(
    best_epoch,
    best_auc,
    color="green",
    s=80,
    zorder=5
)

ax.set_title("Baseline Model: Validation AUC Over Epochs")
ax.set_xlabel("Epoch")
ax.set_ylabel("AUC")
ax.set_xticks(history["Epoch"])
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "baseline_auc.png")
plt.close()

print("Figure 3 saved: baseline_auc.png")



# Figure 4: Overall model comparison
methods = list(experiments.keys())

mean_auc = [
    test_results[method]["Test AUC"].mean()
    for method in methods
]

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(
    methods,
    mean_auc,
    color=colors,
    width=0.55
)

ax.bar_label(bars, fmt="%.4f", padding=5)

ax.set_title("Mean Test AUC Across Training Methods (Seed 42)")
ax.tick_params(axis="x", labelrotation=15)
ax.set_xlabel("Training Method")
ax.set_ylabel("Mean Test AUC")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "model_comparison.png")
plt.close()

print("Figure 4 saved: model_comparison.png")





# Figure 5: Rare-disease AUC comparison
rare_auc = [
    test_results[method].loc[
        test_results[method]["Rare Disease"] == True,
        "Test AUC"
    ].mean()
    for method in methods
]

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(
    methods,
    rare_auc,
    color=colors,
    width=0.55
)

ax.bar_label(bars, fmt="%.4f", padding=5)

ax.set_title("Rare-Disease Test AUC Across Training Methods (Seed 42)")
ax.tick_params(axis="x", labelrotation=15)
ax.set_xlabel("Training Method")
ax.set_ylabel("Mean Rare-Disease Test AUC")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "rare_disease_comparison.png")
plt.close()

print("Figure 5 saved: rare_disease_comparison.png")




# Figure 6: Individual disease AUC comparison
comparison = pd.concat([
    test_results[method]
    .set_index("Disease")["Test AUC"]
    .rename(method)
    for method in methods
], axis=1)

# Sort by baseline performance
comparison = comparison.sort_values("Pretrained BCE")

fig, ax = plt.subplots(figsize=(13, 14))

comparison.plot(
    kind="barh",
    ax=ax,
    color=colors,
    width=0.9
)

# Random classification reference
ax.axvline(
    x=0.5,
    color="gray",
    linestyle="--",
    label="Random Classification"
)

ax.set_title("Individual Disease Test AUC Across Training Methods (Seed 42)")
ax.set_xlabel("Test AUC")
ax.set_ylabel("Disease")
ax.set_xlim(0, 1.0)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.06),
    ncol=3
)
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "individual_disease_comparison.png",
    dpi=300
)
plt.close()

print("Figure 6 saved: individual_disease_comparison.png")




# Figure 7: Loss curves across training methods


fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for ax, (method, data) in zip(axes, histories.items()):

    ax.plot(
        data["Epoch"],
        data["Training Loss"],
        label="Training Loss",
        color="steelblue",
        marker="o"
    )

    ax.plot(
        data["Epoch"],
        data["Validation Loss"],
        label="Validation Loss",
        color="darkorange",
        marker="o"
    )

    # Identify the selected checkpoint
    best_idx = data["Mean AUC"].idxmax()
    best_epoch = data.loc[best_idx, "Epoch"]

    ax.axvline(
        x=best_epoch,
        color="green",
        linestyle="--",
        label=f"Best Epoch ({best_epoch})"
    )

    ax.set_title(method)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(data["Epoch"])
    ax.legend()
    ax.grid(alpha=0.2)

# Hide unused subplots
for ax in axes[len(histories):]:
    ax.set_visible(False)    

fig.suptitle(
    "Training and Validation Loss Across Training Methods (Seed 42)",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "loss_comparison.png",
    dpi=300
)
plt.close()

print("Figure 7 saved: loss_comparison.png")



# Figure 8: Validation AUC across training methods
fig, axes = plt.subplots(1, 2, figsize=(17, 7))

for (method, data), color in zip(histories.items(), colors):

    # Overall validation AUC
    axes[0].plot(
        data["Epoch"],
        data["Mean AUC"],
        label=method,
        color=color,
        marker="o"
    )

    # Rare-disease validation AUC
    axes[1].plot(
        data["Epoch"],
        data["Rare AUC"],
        label=method,
        color=color,
        marker="o"
    )

    # Identify the selected checkpoint
    best_idx = data["Mean AUC"].idxmax()
    best_epoch = data.loc[best_idx, "Epoch"]

    axes[0].scatter(
        best_epoch,
        data.loc[best_idx, "Mean AUC"],
        color=color,
        edgecolor="black",
        s=100,
        zorder=5
    )

    axes[1].scatter(
        best_epoch,
        data.loc[best_idx, "Rare AUC"],
        color=color,
        edgecolor="black",
        s=100,
        zorder=5
    )

axes[0].set_title("Mean Validation AUC")
axes[1].set_title("Rare-Disease Validation AUC")

max_epoch = max(
    data["Epoch"].max()
    for data in histories.values()
)

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC")
    ax.set_xticks(range(1, int(max_epoch) + 1))
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.2)

fig.suptitle(
    "Validation AUC Across Training Methods (Seed 42)",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "validation_auc_comparison.png",
    dpi=300
)
plt.close()

print("Figure 8 saved: validation_auc_comparison.png")

