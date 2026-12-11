import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix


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


# Figure 9: Comparison with published CheXNet results

# Source: Rajpurkar et al. (2017), Table 2
# https://arxiv.org/abs/1711.05225

chexnet_auc = {
    "Atelectasis": 0.8094,
    "Cardiomegaly": 0.9248,
    "Effusion": 0.8638,
    "Infiltration": 0.7345,
    "Mass": 0.8676,
    "Nodule": 0.7802,
    "Pneumonia": 0.7680,
    "Pneumothorax": 0.8887,
    "Consolidation": 0.7901,
    "Edema": 0.8878,
    "Emphysema": 0.9371,
    "Fibrosis": 0.8047,
    "Pleural Thickening": 0.8062,
    "Hernia": 0.9164
}
# Retrieve our improved weighted model results
our_auc = test_results["Improved Weighted BCE"].set_index("Disease")["Test AUC"]

# Convert published CheXNet results into a Series
published_auc = pd.Series(chexnet_auc, name="CheXNet")

# Combine both models by disease name
chexnet_comparison = pd.concat([
    our_auc.rename("Our Model"),
    published_auc
], axis=1)

# Calculate the difference in AUC
chexnet_comparison["Difference"] = (
    chexnet_comparison["Our Model"] -
    chexnet_comparison["CheXNet"]
)

# Sort from lowest to highest AUC for our model
chexnet_comparison = chexnet_comparison.sort_values("Our Model")

# Save comparison results
chexnet_comparison.to_csv(
    RESULTS_DIR / "chexnet_comparison_seed42.csv",
    index_label="Disease",
    float_format="%.4f"
)

print("\nComparison with published CheXNet results:")
print(chexnet_comparison.round(4).to_string())


# Plot individual disease AUC comparison
fig, ax = plt.subplots(figsize=(12, 10))

chexnet_comparison[["Our Model", "CheXNet"]].plot(
    kind="barh",
    ax=ax,
    color=["firebrick", "steelblue"],
    width=0.8
)

# Random classification reference
ax.axvline(
    x=0.5,
    color="gray",
    linestyle="--",
    label="Random Classification"
)

ax.set_title(
    "Our Improved Weighted DenseNet vs. Published CheXNet\n"
    "Seed 42 — Different Patient-Level Test Splits"
)

ax.set_xlabel("Test AUC")
ax.set_ylabel("Disease")
ax.set_xlim(0, 1.0)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=3
)
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "chexnet_comparison.png",
    dpi=300
)

plt.close()

print("Figure 9 saved: chexnet_comparison.png")


# Overall mean AUC comparison
our_mean_auc = chexnet_comparison["Our Model"].mean()
chexnet_mean_auc = chexnet_comparison["CheXNet"].mean()

mean_difference = our_mean_auc - chexnet_mean_auc

# Identify the five rarest diseases
rare_diseases = test_results["Improved Weighted BCE"].loc[
    test_results["Improved Weighted BCE"]["Rare Disease"] == True,
    "Disease"
].tolist()

# Rare-disease AUC comparison
rare_comparison = chexnet_comparison.loc[rare_diseases]

our_rare_auc = rare_comparison["Our Model"].mean()
chexnet_rare_auc = rare_comparison["CheXNet"].mean()

rare_difference = our_rare_auc - chexnet_rare_auc

# Summarize overall and rare-disease performance
chexnet_summary = pd.DataFrame({
    "Metric": ["Mean AUC", "Rare Disease AUC"],
    "Our Model": [our_mean_auc, our_rare_auc],
    "CheXNet": [chexnet_mean_auc, chexnet_rare_auc],
    "Difference": [mean_difference, rare_difference]
})

chexnet_summary.to_csv(
    RESULTS_DIR / "chexnet_summary_seed42.csv",
    index=False,
    float_format="%.4f"
)

print("\nCheXNet comparison summary:")
print(chexnet_summary.round(4).to_string(index=False))

# Count diseases with numerically higher AUC
higher_auc = chexnet_comparison["Difference"] > 0

print(
    f"\nOur model has higher reported AUC on "
    f"{higher_auc.sum()} out of "
    f"{len(chexnet_comparison)} diseases."
)


# Figure 10: Bootstrapped 95% confidence intervals

# Load saved predictions from our improved weighted model
with np.load(
    RESULTS_DIR / "weighted_seed42_improved" / "test_predictions.npz"
) as predictions:
    probabilities = predictions["probabilities"]
    labels = predictions["labels"]
    patient_ids = predictions["patient_ids"]
    disease_names = predictions["disease_names"]


# Bootstrap configuration
N_BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 42

rng = np.random.default_rng(BOOTSTRAP_SEED)

# Identify unique patients
unique_patients = np.unique(patient_ids)

# Group image positions by patient
patient_groups = [
    np.flatnonzero(patient_ids == patient)
    for patient in unique_patients
]

# Store bootstrap AUC results
bootstrap_aucs = np.full(
    (N_BOOTSTRAPS, len(disease_names)),
    np.nan
)


print("\nStarting patient-level bootstrapping...")

for b in range(N_BOOTSTRAPS):

    # Sample patients with replacement
    sampled_patients = rng.integers(
        0,
        len(unique_patients),
        size=len(unique_patients)
    )

    # Retrieve all images belonging to sampled patients
    sampled_indices = np.concatenate([
        patient_groups[p]
        for p in sampled_patients
    ])

    # Retrieve sampled labels and predictions
    sampled_labels = labels[sampled_indices]
    sampled_probs = probabilities[sampled_indices]

    # Calculate AUC for each disease
    for j in range(len(disease_names)):

        y_true = sampled_labels[:, j]
        y_score = sampled_probs[:, j]

        # AUC requires both positive and negative cases
        if len(np.unique(y_true)) == 2:
            bootstrap_aucs[b, j] = roc_auc_score(
                y_true,
                y_score
            )

    # Display progress every 100 iterations
    if (b + 1) % 100 == 0:
        print(f"Bootstrap {b + 1}/{N_BOOTSTRAPS}")

print("Patient-level bootstrapping complete.")


# Calculate original test AUC for each disease
original_aucs = np.array([
    roc_auc_score(labels[:, j], probabilities[:, j])
    for j in range(len(disease_names))
])


# Calculate bootstrapped 95% confidence intervals
lower_bounds = np.nanpercentile(
    bootstrap_aucs, 2.5, axis=0
)

upper_bounds = np.nanpercentile(
    bootstrap_aucs, 97.5, axis=0
)

# Calculate confidence interval width
ci_widths = upper_bounds - lower_bounds

# Count valid bootstrap samples for each disease
valid_bootstraps = np.sum(
    ~np.isnan(bootstrap_aucs), axis=0
)

# Create confidence interval results table
bootstrap_results = pd.DataFrame({
    "Disease": disease_names,
    "Positive Test Cases": labels.sum(axis=0).astype(int),
    "Test AUC": original_aucs,
    "95% CI Lower": lower_bounds,
    "95% CI Upper": upper_bounds,
    "CI Width": ci_widths,
    "Valid Bootstraps": valid_bootstraps
})

# Rank diseases from lowest to highest AUC
bootstrap_results = bootstrap_results.sort_values(
    "Test AUC"
).reset_index(drop=True)

# Save bootstrap confidence interval results
bootstrap_results.to_csv(
    RESULTS_DIR / "bootstrap_confidence_intervals_seed42.csv",
    index=False,
    float_format="%.4f"
)

print("\nPatient-level bootstrap confidence intervals:")
print(bootstrap_results.round(4).to_string(index=False))

# Identify diseases with the greatest estimation uncertainty
widest_intervals = bootstrap_results.nlargest(
    5, "CI Width"
)

print("\nFive diseases with the widest confidence intervals:")
print(
    widest_intervals[
        ["Disease", "Positive Test Cases", "CI Width"]
    ].round(4).to_string(index=False)
)

# Plot bootstrapped confidence intervals
fig, ax = plt.subplots(figsize=(11, 9))

y_positions = np.arange(len(bootstrap_results))

# Draw confidence intervals
ax.hlines(
    y=y_positions,
    xmin=bootstrap_results["95% CI Lower"],
    xmax=bootstrap_results["95% CI Upper"],
    color="steelblue",
    linewidth=2,
    label="95% Confidence Interval"
)

# Plot original test AUC values
ax.scatter(
    bootstrap_results["Test AUC"],
    y_positions,
    color="firebrick",
    s=50,
    zorder=3,
    label="Test AUC"
)

# Disease labels
ax.set_yticks(y_positions)
ax.set_yticklabels(bootstrap_results["Disease"])

# Random classification reference
ax.axvline(
    x=0.5,
    color="gray",
    linestyle="--",
    label="Random Classification"
)

ax.set_title(
    "Individual Disease Test AUC with 95% Confidence Intervals\n"
    "Improved Weighted DenseNet — Seed 42"
)

ax.set_xlabel("Test AUC")
ax.set_ylabel("Disease")
ax.set_xlim(0.5, 1.0)
ax.grid(axis="x", alpha=0.2)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=3
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "bootstrap_confidence_intervals.png",
    dpi=300
)

plt.close()

print("Figure 10 saved: bootstrap_confidence_intervals.png")


# Figure 11: Individual disease ROC curves

roc_results = {}

for j, disease in enumerate(disease_names):

    # Retrieve actual labels and predicted probabilities
    y_true = labels[:, j]
    y_score = probabilities[:, j]

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_score
    )

    # Calculate area under the ROC curve
    disease_auc = auc(fpr, tpr)

    # Store results for visualization
    roc_results[disease] = {
        "FPR": fpr,
        "TPR": tpr,
        "AUC": disease_auc
    }

print("\nROC curves calculated for all diseases.")


# Plot individual disease ROC curves
fig, ax = plt.subplots(figsize=(12, 10))

# Sort diseases by AUC from highest to lowest
sorted_roc = sorted(
    roc_results.items(),
    key=lambda item: item[1]["AUC"],
    reverse=True
)

# Assign a different color to each disease
roc_colors = plt.cm.tab20(
    np.linspace(0, 1, len(sorted_roc))
)

# Plot each disease
for i, (disease, values) in enumerate(sorted_roc):

    ax.plot(
        values["FPR"],
        values["TPR"],
        color=roc_colors[i],
        linewidth=1.8,
        label=f"{disease} (AUC = {values['AUC']:.4f})"
    )

# Random classification reference
ax.plot(
    [0, 1],
    [0, 1],
    color="gray",
    linestyle="--",
    label="Random Classification (AUC = 0.5)"
)

ax.set_title(
    "ROC Curves for All 14 Diseases\n"
    "Improved Weighted DenseNet — Seed 42"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "individual_disease_roc_curves.png",
    dpi=300
)

plt.close()

print("Figure 11 saved: individual_disease_roc_curves.png")


# Figure 12: Macro-average ROC comparison across models

fig, ax = plt.subplots(figsize=(11, 9))

# Common false positive rate values
mean_fpr = np.linspace(0, 1, 1000)

for i, (method, folder) in enumerate(experiments.items()):

    # Load saved test predictions
    with np.load(
        RESULTS_DIR / folder / "test_predictions.npz"
    ) as predictions:

        model_labels = predictions["labels"]
        model_probs = predictions["probabilities"]
        model_diseases = predictions["disease_names"]

    interpolated_tprs = []
    disease_aucs = []

    # Calculate ROC curve for each disease
    for j in range(len(model_diseases)):

        y_true = model_labels[:, j]
        y_score = model_probs[:, j]

        if len(np.unique(y_true)) != 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_score)

        # Interpolate onto common FPR values
        interpolated_tpr = np.interp(
            mean_fpr, fpr, tpr
        )

        interpolated_tprs.append(interpolated_tpr)
        disease_aucs.append(auc(fpr, tpr))

    # Calculate macro-average ROC and AUC
    mean_tpr = np.mean(interpolated_tprs, axis=0)
    macro_auc = np.mean(disease_aucs)

    ax.plot(
        mean_fpr,
        mean_tpr,
        color=colors[i],
        linewidth=2,
        label=f"{method} (AUC = {macro_auc:.4f})"
    )

    print(f"{method} macro-average AUC: {macro_auc:.4f}")


# Random classification reference
ax.plot(
    [0, 1],
    [0, 1],
    color="gray",
    linestyle="--",
    label="Random Classification (AUC = 0.5)"
)

ax.set_title(
    "Macro-Average ROC Comparison Across Models\n"
    "All 14 Diseases — Seed 42"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower right", fontsize=10)
ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "model_roc_comparison.png",
    dpi=300
)

plt.close()

print("Figure 12 saved: model_roc_comparison.png")


# Step 13: Error analysis

# Fixed classification threshold
CLASSIFICATION_THRESHOLD = 0.5

# Convert predicted probabilities into binary predictions
binary_predictions = (
    probabilities >= CLASSIFICATION_THRESHOLD
).astype(int)

print("\nStarting error analysis...")
print(f"Classification threshold: {CLASSIFICATION_THRESHOLD}")
print(f"Prediction shape: {binary_predictions.shape}")


# Store confusion matrix results
confusion_results = []

for j, disease in enumerate(disease_names):

    # Actual and predicted labels
    y_true = labels[:, j].astype(int)
    y_pred = binary_predictions[:, j]

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Store results
    confusion_results.append({
        "Disease": disease,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn
    })

# Convert results into a DataFrame
confusion_df = pd.DataFrame(confusion_results)

print("\nConfusion matrix results:")
print(confusion_df.to_string(index=False))

# Verify that all test images are accounted for
confusion_df["Total Cases"] = (
    confusion_df["True Positives"]
    + confusion_df["True Negatives"]
    + confusion_df["False Positives"]
    + confusion_df["False Negatives"]
)

assert (confusion_df["Total Cases"] == len(labels)).all()

print("\nAll confusion matrix totals verified.")

# Retrieve confusion matrix values
tp = confusion_df["True Positives"]
tn = confusion_df["True Negatives"]
fp = confusion_df["False Positives"]
fn = confusion_df["False Negatives"]

# Calculate sensitivity (recall)
confusion_df["Sensitivity"] = (
    tp / (tp + fn).replace(0, np.nan)
)

# Calculate specificity
confusion_df["Specificity"] = (
    tn / (tn + fp).replace(0, np.nan)
)

# Calculate precision
confusion_df["Precision"] = (
    tp / (tp + fp).replace(0, np.nan)
)

# Calculate F1-score
confusion_df["F1 Score"] = (
    2 * tp / (2 * tp + fp + fn).replace(0, np.nan)
)

# Calculate false negative and false positive rates
confusion_df["False Negative Rate"] = (
    1 - confusion_df["Sensitivity"]
)

confusion_df["False Positive Rate"] = (
    1 - confusion_df["Specificity"]
)


# Include test AUC for comparison
confusion_df["Test AUC"] = original_aucs

# Include actual positive and negative case counts
confusion_df["Positive Test Cases"] = tp + fn
confusion_df["Negative Test Cases"] = tn + fp

# Display classification metrics
print("\nIndividual disease classification metrics:")

print(
    confusion_df[
        [
            "Disease",
            "Test AUC",
            "Sensitivity",
            "Specificity",
            "Precision",
            "F1 Score"
        ]
    ].round(4).to_string(index=False)
)


# Include classification threshold
confusion_df["Threshold"] = CLASSIFICATION_THRESHOLD

# Save complete error analysis results
confusion_df.to_csv(
    RESULTS_DIR / "error_analysis_seed42.csv",
    index=False,
    float_format="%.4f"
)

print("\nError analysis results saved.")


# Identify diseases with the highest missed detection rates
highest_fn_rates = confusion_df.nlargest(
    5, "False Negative Rate"
)

print("\nFive diseases with the highest false negative rates:")

print(
    highest_fn_rates[
        [
            "Disease",
            "Positive Test Cases",
            "False Negatives",
            "Sensitivity",
            "False Negative Rate"
        ]
    ].round(4).to_string(index=False)
)


# Identify diseases with the highest false alarm rates
highest_fp_rates = confusion_df.nlargest(
    5, "False Positive Rate"
)

print("\nFive diseases with the highest false positive rates:")

print(
    highest_fp_rates[
        [
            "Disease",
            "Negative Test Cases",
            "False Positives",
            "Specificity",
            "False Positive Rate"
        ]
    ].round(4).to_string(index=False)
)

# Calculate macro-average classification metrics
metric_columns = [
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1 Score",
    "False Negative Rate",
    "False Positive Rate"
]

macro_metrics = confusion_df[metric_columns].mean()

print("\nMacro-average classification metrics:")
print(macro_metrics.round(4).to_string())


# Figure 13: Individual disease confusion matrices

fig, axes = plt.subplots(4, 4, figsize=(18, 17))

axes = axes.flatten()

for i, (_, row) in enumerate(confusion_df.iterrows()):

    ax = axes[i]

    # Reconstruct confusion matrix
    cm = np.array([
        [row["True Negatives"], row["False Positives"]],
        [row["False Negatives"], row["True Positives"]]
    ], dtype=int)

    # Normalize by actual class
    cm_normalized = cm / cm.sum(axis=1, keepdims=True)

    # Display normalized confusion matrix
    im = ax.imshow(
        cm_normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    # Display counts and percentages
    for r in range(2):
        for c in range(2):

            ax.text(
                c,
                r,
                f"{cm[r, c]:,}\n({cm_normalized[r, c]:.1%})",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if cm_normalized[r, c] > 0.5
                else "black"
            )

    ax.set_title(row["Disease"], fontsize=12)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticklabels(["Negative", "Positive"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")


# Hide unused subplots
for i in range(len(confusion_df), len(axes)):
    axes[i].axis("off")

fig.suptitle(
    "Individual Disease Confusion Matrices\n"
    "Improved Weighted DenseNet — Seed 42 — Threshold 0.5",
    fontsize=18
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    FIGURES_DIR / "individual_confusion_matrices.png",
    dpi=300
)

plt.close()

print("Figure 13 saved: individual_confusion_matrices.png")


# Figure 14: Individual disease classification metrics

# Sort diseases by F1-score
metric_results = confusion_df.sort_values(
    "F1 Score"
)

fig, ax = plt.subplots(figsize=(14, 12))

y_positions = np.arange(len(metric_results))
bar_height = 0.19

# Metrics and corresponding colors
metrics = [
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1 Score"
]

metric_colors = [
    "steelblue",
    "seagreen",
    "darkorange",
    "mediumpurple"
]

# Plot each classification metric
for i, metric in enumerate(metrics):

    offset = (i - 1.5) * bar_height

    ax.barh(
        y_positions + offset,
        metric_results[metric],
        height=bar_height,
        color=metric_colors[i],
        label=metric
    )


ax.set_yticks(y_positions)
ax.set_yticklabels(metric_results["Disease"])

ax.set_title(
    "Individual Disease Classification Metrics\n"
    "Improved Weighted DenseNet — Seed 42 — Threshold 0.5"
)

ax.set_xlabel("Metric Score")
ax.set_ylabel("Disease")

ax.set_xlim(0, 1.0)
ax.grid(axis="x", alpha=0.2)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.06),
    ncol=4
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "disease_classification_metrics.png",
    dpi=300
)

plt.close()

print("Figure 14 saved: disease_classification_metrics.png") 


# Step 14: Multi-seed statistical analysis

SEEDS = [42, 123, 2026]

multi_seed_experiments = {
    "Pretrained BCE": "baseline_seed{seed}",
    "From Scratch": "scratch_seed{seed}",
    "Weighted BCE": "weighted_seed{seed}",
    "Improved BCE": "baseline_seed{seed}_improved",
    "Improved Weighted BCE": "weighted_seed{seed}_improved",
    "Simple CNN": "simple_seed{seed}_full"
}

# Store completed experiment results
multi_seed_results = []

for method, folder_pattern in multi_seed_experiments.items():

    for seed in SEEDS:

        # Construct experiment directory
        folder = folder_pattern.format(seed=seed)

        summary_path = RESULTS_DIR / folder / "summary.csv"
        test_path = RESULTS_DIR / folder / "test_results.csv"

        # Skip experiments that have not finished
        if not summary_path.exists() or not test_path.exists():
            print(f"Pending: {method} — Seed {seed}")
            continue

        # Load completed experiment results
        summary = pd.read_csv(summary_path)
        disease_results = pd.read_csv(test_path)

        # Calculate mean test AUC
        mean_auc = disease_results["Test AUC"].mean()

        # Calculate rare disease AUC
        rare_auc = disease_results.loc[
            disease_results["Rare Disease"] == True,
            "Test AUC"
        ].mean()

        # Store experiment results
        multi_seed_results.append({
            "Method": method,
            "Seed": seed,
            "Mean Test AUC": mean_auc,
            "Rare Disease AUC": rare_auc
        })

        print(f"Loaded: {method} — Seed {seed}")


# Create multi-seed results DataFrame
multi_seed_df = pd.DataFrame(multi_seed_results)

print("\nCompleted multi-seed experiment results:")

print(
    multi_seed_df.round(4).to_string(index=False)
)

print(
    f"\nCompleted experiments: "
    f"{len(multi_seed_df)}/"
    f"{len(multi_seed_experiments) * len(SEEDS)}"
)


# Calculate statistics across random seeds
multi_seed_summary = multi_seed_df.groupby(
    "Method", sort=False
).agg(
    Seeds_Completed=("Seed", "nunique"),
    Mean_Test_AUC=("Mean Test AUC", "mean"),
    Std_Test_AUC=("Mean Test AUC", "std"),
    Mean_Rare_AUC=("Rare Disease AUC", "mean"),
    Std_Rare_AUC=("Rare Disease AUC", "std")
).reset_index()

# Determine experiment completion status
multi_seed_summary["Status"] = np.where(
    multi_seed_summary["Seeds_Completed"] == len(SEEDS),
    "Complete",
    "Preliminary"
)

print("\nMulti-seed statistical summary:")

print(
    multi_seed_summary.round(4).to_string(index=False)
)

# Export individual experiment results
multi_seed_df.to_csv(
    RESULTS_DIR / "multi_seed_results.csv",
    index=False,
    float_format="%.4f"
)

print("\nIndividual seed results saved.")


# Export aggregated statistical results
multi_seed_summary.to_csv(
    RESULTS_DIR / "multi_seed_summary.csv",
    index=False,
    float_format="%.4f",
    na_rep="NaN"
)

print("Multi-seed statistical summary saved.")


# Figure 15: Multi-seed mean test AUC comparison

fig, ax = plt.subplots(figsize=(12, 7))

x_positions = np.arange(len(multi_seed_summary))

for i, (_, row) in enumerate(multi_seed_summary.iterrows()):

    mean_auc = row["Mean_Test_AUC"]
    std_auc = row["Std_Test_AUC"]
    seed_count = row["Seeds_Completed"]

    # Only display error bars when multiple seeds exist
    error = std_auc if pd.notna(std_auc) else None

    # Plot mean AUC and standard deviation
    ax.bar(
        i,
        mean_auc,
        yerr=error,
        capsize=6,
        color=colors[i],
        alpha=1.0 if seed_count == len(SEEDS) else 0.5,
        edgecolor="black",
        width=0.65
    )

    # Position label above error bar
    label_height = mean_auc + (
        std_auc if pd.notna(std_auc) else 0
    )

    ax.text(
        i,
        label_height + 0.015,
        f"{mean_auc:.4f}\n(n={seed_count})",
        ha="center",
        va="bottom",
        fontsize=10
    )


ax.set_xticks(x_positions)

ax.set_xticklabels(
    multi_seed_summary["Method"],
    rotation=20,
    ha="right"
)

ax.set_ylabel("Mean Test AUC")

ax.set_title(
    "Multi-Seed Mean Test AUC Comparison\n"
    "Error Bars Represent ±1 Standard Deviation"
)

ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.2)

fig.text(
    0.5,
    0.01,
    "Faded bars indicate incomplete experiments. "
    "n = number of completed seeds.",
    ha="center",
    fontsize=10
)

plt.tight_layout(rect=[0, 0.04, 1, 1])

plt.savefig(
    FIGURES_DIR / "multi_seed_mean_auc.png",
    dpi=300
)

plt.close()

print("Figure 15 saved: multi_seed_mean_auc.png")


# Figure 16: Multi-seed rare disease AUC comparison

fig, ax = plt.subplots(figsize=(12, 7))

x_positions = np.arange(len(multi_seed_summary))

for i, (_, row) in enumerate(multi_seed_summary.iterrows()):

    mean_auc = row["Mean_Rare_AUC"]
    std_auc = row["Std_Rare_AUC"]
    seed_count = row["Seeds_Completed"]

    # Only display error bars when multiple seeds exist
    error = std_auc if pd.notna(std_auc) else None

    # Plot rare disease AUC
    ax.bar(
        i,
        mean_auc,
        yerr=error,
        capsize=6,
        color=colors[i],
        alpha=1.0 if seed_count == len(SEEDS) else 0.5,
        edgecolor="black",
        width=0.65
    )

    # Position label above error bar
    label_height = mean_auc + (
        std_auc if pd.notna(std_auc) else 0
    )

    ax.text(
        i,
        label_height + 0.015,
        f"{mean_auc:.4f}\n(n={seed_count})",
        ha="center",
        va="bottom",
        fontsize=10
    )


ax.set_xticks(x_positions)

ax.set_xticklabels(
    multi_seed_summary["Method"],
    rotation=20,
    ha="right"
)

ax.set_ylabel("Mean Rare Disease AUC")

ax.set_title(
    "Multi-Seed Rare Disease AUC Comparison\n"
    "Error Bars Represent ±1 Standard Deviation"
)

ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.2)

fig.text(
    0.5,
    0.01,
    "Faded bars indicate incomplete experiments. "
    "n = number of completed seeds.",
    ha="center",
    fontsize=10
)

plt.tight_layout(rect=[0, 0.04, 1, 1])

plt.savefig(
    FIGURES_DIR / "multi_seed_rare_auc.png",
    dpi=300
)

plt.close()

print("Figure 16 saved: multi_seed_rare_auc.png")


# Step 14G: Per-disease multi-seed analysis

multi_seed_disease_results = []

for method, folder_pattern in multi_seed_experiments.items():

    for seed in SEEDS:

        folder = folder_pattern.format(seed=seed)

        test_path = RESULTS_DIR / folder / "test_results.csv"
        summary_path = RESULTS_DIR / folder / "summary.csv"

        # Skip incomplete experiments
        if not test_path.exists() or not summary_path.exists():
            continue

        disease_results = pd.read_csv(test_path)

        disease_results["Method"] = method
        disease_results["Seed"] = seed

        multi_seed_disease_results.append(disease_results)

# Combine individual disease results
multi_seed_disease_df = pd.concat(
    multi_seed_disease_results,
    ignore_index=True
)

# Calculate per-disease mean and standard deviation
disease_seed_summary = multi_seed_disease_df.groupby(
    ["Method", "Disease", "Rare Disease"],
    sort=False
).agg(
    Seeds_Completed=("Seed", "nunique"),
    Mean_AUC=("Test AUC", "mean"),
    Std_AUC=("Test AUC", "std"),
    Min_AUC=("Test AUC", "min"),
    Max_AUC=("Test AUC", "max")
).reset_index()

# Calculate performance range
disease_seed_summary["AUC_Range"] = (
    disease_seed_summary["Max_AUC"]
    - disease_seed_summary["Min_AUC"]
)

# Identify completed three-seed evaluations
disease_seed_summary["Status"] = np.where(
    disease_seed_summary["Seeds_Completed"] == len(SEEDS),
    "Complete",
    "Preliminary"
)


# Examine our improved weighted model
weighted_disease_summary = disease_seed_summary.loc[
    disease_seed_summary["Method"] == "Improved Weighted BCE"
].copy()

weighted_disease_summary = weighted_disease_summary.sort_values(
    "Std_AUC",
    ascending=False
)

print("\nImproved Weighted BCE per-disease variability:")

print(
    weighted_disease_summary[
        [
            "Disease",
            "Seeds_Completed",
            "Mean_AUC",
            "Std_AUC",
            "Min_AUC",
            "Max_AUC",
            "AUC_Range"
        ]
    ].round(4).to_string(index=False)
)


# Export individual disease results across seeds
multi_seed_disease_df.to_csv(
    RESULTS_DIR / "multi_seed_disease_results.csv",
    index=False,
    float_format="%.4f"
)

# Export per-disease statistical summary
disease_seed_summary.to_csv(
    RESULTS_DIR / "multi_seed_disease_summary.csv",
    index=False,
    float_format="%.4f",
    na_rep="NaN"
)

print("\nPer-disease multi-seed results saved.")


# Step 15A: Controlled ablation analysis

ablation_comparisons = [
    {
        "Component": "ImageNet Pretraining",
        "Reference": "From Scratch",
        "Modified": "Pretrained BCE"
    },
    {
        "Component": "Original Class Weighting",
        "Reference": "Pretrained BCE",
        "Modified": "Weighted BCE"
    },
    {
        "Component": "Square-Root Class Weighting",
        "Reference": "Improved BCE",
        "Modified": "Improved Weighted BCE"
    }
]

ablation_results = []



for comparison in ablation_comparisons:

    reference_method = comparison["Reference"]
    modified_method = comparison["Modified"]

    for seed in SEEDS:

        reference_folder = multi_seed_experiments[
            reference_method
        ].format(seed=seed)

        modified_folder = multi_seed_experiments[
            modified_method
        ].format(seed=seed)

        reference_path = (
            RESULTS_DIR / reference_folder / "summary.csv"
        )

        modified_path = (
            RESULTS_DIR / modified_folder / "summary.csv"
        )

        # Only compare seeds completed by both methods
        if not reference_path.exists() or not modified_path.exists():
            continue

        reference = pd.read_csv(reference_path).iloc[0]
        modified = pd.read_csv(modified_path).iloc[0]

        ablation_results.append({
            "Component": comparison["Component"],
            "Reference": reference_method,
            "Modified": modified_method,
            "Seed": seed,

            "Reference Mean AUC": reference["Mean Test AUC"],
            "Modified Mean AUC": modified["Mean Test AUC"],

            "Mean AUC Change": (
                modified["Mean Test AUC"]
                - reference["Mean Test AUC"]
            ),

            "Reference Rare AUC": reference["Rare Disease Test AUC"],
            "Modified Rare AUC": modified["Rare Disease Test AUC"],

            "Rare AUC Change": (
                modified["Rare Disease Test AUC"]
                - reference["Rare Disease Test AUC"]
            )
        })

ablation_df = pd.DataFrame(ablation_results)

ablation_summary = ablation_df.groupby(
    ["Component", "Reference", "Modified"],
    sort=False
).agg(
    Seeds_Compared=("Seed", "nunique"),
    Mean_AUC_Change=("Mean AUC Change", "mean"),
    Std_AUC_Change=("Mean AUC Change", "std"),
    Rare_AUC_Change=("Rare AUC Change", "mean"),
    Std_Rare_AUC_Change=("Rare AUC Change", "std")
).reset_index()

ablation_df.to_csv(
    RESULTS_DIR / "ablation_results.csv",
    index=False,
    float_format="%.4f"
)

ablation_summary.to_csv(
    RESULTS_DIR / "ablation_summary.csv",
    index=False,
    float_format="%.4f",
    na_rep="NaN"
)

print("\nControlled ablation summary:")
print(ablation_summary.round(4).to_string(index=False))

print("\nAblation results saved.")



# Step 15B: Dataset summary

dataset_summary = pd.read_csv(
    RESULTS_DIR / "baseline_seed42" / "disease_distribution.csv"
)

TRAIN_SIZE = 79425
VAL_SIZE = 10979
TEST_SIZE = 21716

TOTAL_SIZE = TRAIN_SIZE + VAL_SIZE + TEST_SIZE

print("\nDataset distribution columns:")
print(dataset_summary.columns.tolist())


split_summary = pd.DataFrame({
    "Split": ["Training", "Validation", "Testing", "Total"],
    "Images": [
        TRAIN_SIZE,
        VAL_SIZE,
        TEST_SIZE,
        TOTAL_SIZE
    ],
    "Patients": [21563, 3081, 6161, 30805]
})

split_summary["Percentage"] = (
    split_summary["Images"] / TOTAL_SIZE * 100
)

split_summary.to_csv(
    RESULTS_DIR / "dataset_split_summary.csv",
    index=False,
    float_format="%.2f"
)

print("\nDataset split summary:")
print(split_summary.round(2).to_string(index=False))


# Prepare training disease distribution
disease_prevalence = dataset_summary[
    ["Disease", "Positive", "Negative", "Prevalence (%)"]
].copy()

disease_prevalence = disease_prevalence.rename(columns={
    "Positive": "Training Positive",
    "Negative": "Training Negative",
    "Prevalence (%)": "Training Prevalence (%)"
})


# Calculate testing disease distribution
test_distribution = pd.DataFrame({
    "Disease": disease_names,
    "Testing Positive": labels.sum(axis=0).astype(int)
})

test_distribution["Testing Negative"] = (
    TEST_SIZE - test_distribution["Testing Positive"]
)

test_distribution["Testing Prevalence (%)"] = (
    test_distribution["Testing Positive"] / TEST_SIZE * 100
)

# Combine training and testing distributions
disease_prevalence = disease_prevalence.merge(
    test_distribution,
    on="Disease",
    validate="one_to_one"
)


# Identify the five rarest training diseases
rare_labels = disease_prevalence.nsmallest(
    5, "Training Positive"
)["Disease"]

disease_prevalence["Rare Disease"] = (
    disease_prevalence["Disease"].isin(rare_labels)
)

disease_prevalence = disease_prevalence.sort_values(
    "Training Positive",
    ascending=False
)

disease_prevalence.to_csv(
    RESULTS_DIR / "dataset_disease_summary.csv",
    index=False,
    float_format="%.4f"
)

print("\nDataset disease summary:")
print(disease_prevalence.round(4).to_string(index=False))

print("\nDataset summary tables saved.")


# Step 15C: Training configuration comparison

configuration_results = []

for method, folder_pattern in multi_seed_experiments.items():

    for seed in SEEDS:

        folder = folder_pattern.format(seed=seed)
        summary_path = RESULTS_DIR / folder / "summary.csv"

        if not summary_path.exists():
            continue

        config = pd.read_csv(summary_path).iloc[0]

        configuration_results.append({
            "Method": method,
            "Seed": seed,
            "Split Seed": config.get("Split Seed", 42),
            "Maximum Epochs": config.get("Maximum Epochs", 20),
            "Actual Epochs": config.get("Epochs"),
            "Best Epoch": config.get("Best Epoch"),
            "Patience": config.get("Patience", 0),
            "Minimum Delta": config.get("Minimum Delta", 0.0001),
            "Augmentation": config.get("Augmentation", False),
            "Dropout": config.get("Dropout", 0.0),
            "Weight Decay": config.get("Weight Decay", 0.01),
            "Scheduler": config.get("Scheduler", False),
            "Class Weight Power": (
                config.get("Class Weight Power", 1.0)
                if "Weighted" in method else "N/A"
            ),
            "Initial Learning Rate": 0.0001,
            "Batch Size": 32,
            "Optimizer": "AdamW",
            "Image Size": "224x224"
        })


configuration_df = pd.DataFrame(configuration_results)

configuration_df.to_csv(
    RESULTS_DIR / "training_configurations.csv",
    index=False
)

print("\nTraining configurations:")
print(configuration_df.to_string(index=False))

print("\nTraining configuration table saved.")



# Step 15D: Hardware and training duration summary

duration_results = []

for method, folder_pattern in multi_seed_experiments.items():

    for seed in SEEDS:

        folder = folder_pattern.format(seed=seed)

        history_path = RESULTS_DIR / folder / "training_history.csv"
        summary_path = RESULTS_DIR / folder / "summary.csv"

        if not history_path.exists() or not summary_path.exists():
            continue

        history = pd.read_csv(history_path)

        total_seconds = history["Epoch Time (s)"].sum()
        total_minutes = total_seconds / 60
        average_epoch_minutes = total_minutes / len(history)

        duration_results.append({
            "Method": method,
            "Seed": seed,
            "Completed Epochs": len(history),
            "Total Training Minutes": total_minutes,
            "Total Training Hours": total_minutes / 60,
            "Average Epoch Minutes": average_epoch_minutes,
            "GPU": "NVIDIA GeForce RTX 3060"
        })


duration_df = pd.DataFrame(duration_results)

duration_df.to_csv(
    RESULTS_DIR / "training_durations.csv",
    index=False,
    float_format="%.2f"
)

print("\nIndividual training durations:")
print(duration_df.round(2).to_string(index=False))


duration_summary = duration_df.groupby(
    "Method",
    sort=False
).agg(
    Completed_Seeds=("Seed", "nunique"),
    Mean_Training_Minutes=("Total Training Minutes", "mean"),
    Std_Training_Minutes=("Total Training Minutes", "std"),
    Mean_Epoch_Minutes=("Average Epoch Minutes", "mean"),
    Total_Training_Hours=("Total Training Hours", "sum")
).reset_index()

duration_summary.to_csv(
    RESULTS_DIR / "training_duration_summary.csv",
    index=False,
    float_format="%.2f",
    na_rep="NaN"
)

print("\nTraining duration summary:")
print(duration_summary.round(2).to_string(index=False))

print(
    f"\nTotal training hours across completed experiments: "
    f"{duration_df['Total Training Hours'].sum():.2f}"
)

print("\nTraining duration tables saved.")

