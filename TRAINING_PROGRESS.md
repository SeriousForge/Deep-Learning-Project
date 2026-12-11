# Chest X-Ray Classification — Research and Training Progress

**Course:** CSCI 6379 — Deep Learning  
**Dataset:** NIH ChestX-ray14  
**Repository:** [Deep-Learning-Project](https://github.com/SeriousForge/Deep-Learning-Project)  
**Working branch:** `training-experiments`  
**Last updated:** December 8, 2026  
**Deadline:** December 10, 2026

## 1. Project objective

Develop and evaluate deep learning models that identify 14 chest X-ray disease labels. This is a multi-label classification problem: one image may contain multiple disease labels. Our goal is to compare training methods and improve overall and rare-disease classification performance using DenseNet-121.

### Research questions

1. Does ImageNet pretraining improve mean AUC compared with training from scratch?
2. Does class-weighted binary cross-entropy improve rare-disease AUC compared with standard BCE?
3. Which diseases are most difficult to classify, and how do our results compare with the published CheXNet results?

## 2. Dataset and experimental setup

| Setting | Value |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Total images | 112,120 |
| Training images | 79,425 |
| Validation images | 10,979 |
| Test images | 21,716 |
| Split | Custom patient-level split; fixed split seed 42 |
| Input | 3 × 224 × 224 |
| Output | 14 logits |
| Main architecture | DenseNet-121 |
| Simple baseline | Three-layer CNN |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Training seeds | 42, 123, 2026 (planned) |
| Hardware | NVIDIA GeForce RTX 3060 |
| Primary metric | Mean ROC-AUC across 14 diseases |
| Secondary metric | Mean ROC-AUC across five rare diseases |

Rare diseases are defined using the training positive-case counts: Hernia, Pneumonia, Fibrosis, Edema and Emphysema. The same patient-level split and rare-disease definition are retained across runs.

- [x] Load and preprocess dataset
- [x] Create patient-level training, validation and test splits
- [x] Verify no patient overlap
- [x] Verify positive and negative examples for every disease in validation and test sets
- [x] Calculate disease distribution and class weights
- [x] Verify model output dimensions and CUDA availability
- [x] Fix dataset split seed independently of training seed

**Protocol note:** The implemented custom patient-level split differs from the official NIH test-list approach described in the proposal. Document this difference in the final report. Do not change the split midway through the experiments.

## 3. Training methods

| Method | Description |
|---|---|
| Simple CNN | Small CNN trained from scratch using standard BCE; simple baseline |
| Pretrained BCE | ImageNet-pretrained DenseNet-121 with standard BCE; strong baseline |
| From Scratch | DenseNet-121 with randomly initialized weights and standard BCE |
| Weighted BCE | Pretrained DenseNet-121 with positive-class weights equal to negatives / positives |
| Improved BCE | Pretrained DenseNet-121 with standard BCE, augmentation, dropout, stronger weight decay, LR scheduling and early stopping |
| Improved Weighted BCE | Same improved configuration, with square-root positive-class weighting |

Standard BCE runs do not apply positive-class weights even if the weights appear in the saved disease distribution/results.

## 4. Performance improvement checklist

- [x] Preserve original experiments and results
- [x] Implement early stopping (patience 4, minimum improvement 0.0001)
- [x] Implement and train simple CNN baseline
- [x] Implement training-only data augmentation (affine transformations and brightness/contrast jitter)
- [x] Implement classifier dropout (0.3 for improved runs)
- [x] Increase weight decay (0.05 for improved runs; original 0.01)
- [x] Implement ReduceLROnPlateau (factor 0.5, patience 1, minimum LR 0.000001)
- [x] Implement square-root class weighting (weight power 0.5)
- [x] Complete first full run for every method
- [ ] Complete additional training seeds
- [ ] Calculate mean and standard deviation across seeds
- [ ] Evaluate patience 6 as a separate experiment after the current round, if time permits
- [ ] Complete final analysis and document limitations

## 5. Training progress

**Completed: 6/18 planned main runs (33.3%).** Pilot runs are excluded.

| Method | Seed 42 | Seed 123 | Seed 2026 |
|---|---|---|---|
| Simple CNN | Done | Pending | Pending |
| Pretrained BCE | Done | Pending | Pending |
| From Scratch | Done | Pending | Pending |
| Weighted BCE | Done | Pending | Pending |
| Improved BCE | Done | Pending | Pending |
| Improved Weighted BCE | Done | Pending | Pending |

### Seed 42 results

| Method | Best epoch | Actual epochs | Best val AUC | Mean test AUC | Rare test AUC | Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| Simple CNN | 14 | 18 | 0.7125 | 0.7038 | 0.7271 | 69.98 |
| Pretrained BCE | 2 | 20 | 0.8329 | 0.8304 | 0.8426 | 164.33 |
| From Scratch | 7 | 20 | 0.7896 | 0.7880 | 0.7946 | 166.24 |
| Weighted BCE | 5 | 20 | 0.8263 | 0.8238 | 0.8411 | 79.59* |
| Improved BCE | 3 | 7 | 0.8371 | 0.8310 | 0.8491 | 82.34 |
| Improved Weighted BCE | 3 | 7 | 0.8388 | 0.8365 | 0.8634 | 84.41 |

*Weighted BCE time is the resumed portion only, not the complete training duration.*

### Preliminary findings

- ImageNet pretraining improved mean test AUC by 0.0424 compared with DenseNet trained from scratch.
- Original class weighting did not improve overall or rare-disease AUC compared with original pretrained BCE.
- Improved square-root weighting increased mean test AUC by 0.0055 and rare-disease AUC by 0.0143 compared with Improved BCE.
- Hernia AUC increased from 0.8384 to 0.8952 between the two improved methods.
- Improved Weighted BCE currently has the highest validation and test mean AUC.
- All DenseNet methods outperformed the Simple CNN on mean and rare-disease test AUC.
- Original DenseNet loss curves show overfitting; improved methods stopped earlier.
- Infiltration and Nodule are among the more difficult disease labels.

These findings are preliminary single-seed observations, not statistically established improvements. The combined improved configuration does not isolate the individual effects of augmentation, regularization, scheduling and early stopping.

## 6. Reproducing experiments

Run commands from the repository root with the project virtual environment active. Replace seed 42 with 123 or 2026 for the remaining runs. Do not rerun completed commands into existing output directories.

```powershell
python train.py --experiment baseline --epochs 20 --seed 42
python train.py --experiment scratch --epochs 20 --seed 42
python train.py --experiment weighted --epochs 20 --seed 42
python train.py --experiment simple --epochs 20 --seed 42 --version full --patience 4 --min-delta 0.0001
python train.py --experiment baseline --epochs 20 --seed 42 --version improved --patience 4 --min-delta 0.0001 --augment --dropout 0.3 --weight-decay 0.05 --scheduler
python train.py --experiment weighted --epochs 20 --seed 42 --version improved --patience 4 --min-delta 0.0001 --augment --dropout 0.3 --weight-decay 0.05 --scheduler --weight-power 0.5
```

Keep the original 20-epoch protocol for the original methods and patience 4 for the improved methods and simple CNN to maintain consistency across seeds. If the protocol must change, use a separate version and document the change. Commands above reflect the current implementation and should be checked against `python train.py --help` before launching new runs.

### Saved outputs

```text
results/<run_name>/
    disease_distribution.csv
    summary.csv
    test_results.csv
    training_history.csv
    test_predictions.npz
checkpoints/<run_name>/
    best.pt
    latest.pt
```

Select checkpoints using mean validation AUC. Test predictions have already been generated for the initial runs; avoid using test scores to choose further hyperparameters. Record any exploratory test comparisons as such.

## 7. Visualization progress

| Status | Figure | File |
|---|---|---|
| Done | 1. Disease distribution | `disease_distribution.png` |
| Done | 2. Baseline loss curves | `baseline_loss.png` |
| Done | 3. Baseline validation AUC | `baseline_auc.png` |
| Done | 4. Mean test AUC comparison | `model_comparison.png` |
| Done | 5. Rare-disease test AUC comparison | `rare_disease_comparison.png` |
| Done | 6. Individual disease AUC comparison | `individual_disease_comparison.png` |
| Done | 7. Training and validation loss comparison | `loss_comparison.png` |
| Done | 8. Validation AUC comparison | `validation_auc_comparison.png` |
| Done | 9. Published CheXNet comparison | `chexnet_comparison.png` |
| Pending | 10. ROC curves | TBD |
| Pending | Error analysis | TBD |
| Pending | Multi-seed mean/std and error bars | TBD |
| Pending | Ablation comparison | TBD |
| Pending | Architecture and pipeline diagram | TBD |

- [x] Update Figures 4–8 to include all six seed-42 methods
- [x] Generate and visually verify Figures 4–8
- [ ] Add published CheXNet results from the original paper
- [ ] Generate ROC curves from saved predictions
- [ ] Analyze classification errors (choose thresholds without tuning on test data)
- [ ] Update final comparison figures after additional seeds

Regenerate current figures with:

```powershell
python visual_results.py
```

The current figures represent seed 42 only. Weighted and unweighted loss values have different scales and should not be compared directly. CheXNet uses a different evaluation protocol, so its published AUCs are contextual reference values rather than a controlled head-to-head comparison.


### Patient-Level Bootstrap Analysis — Completed (Seed 42)

- [x] Inspect saved test predictions.
- [x] Verify patient IDs and disease labels.
- [x] Implement patient-level bootstrap resampling.
- [x] Perform 1,000 bootstrap iterations.
- [x] Calculate 95% confidence intervals for all 14 diseases.
- [x] Rank diseases by test AUC.
- [x] Export confidence interval results.
- [x] Generate Figure 10.
- [x] Verify all bootstrap results.

#### Key Findings

- All 14 diseases had 1,000 valid bootstrap samples.
- Infiltration had the lowest AUC (0.7025).
- Emphysema had the highest AUC (0.9196).
- Hernia had the widest confidence interval
  (0.8263–0.9493), with only 33 positive test images.
- Effusion had the narrowest confidence interval
  (0.8717–0.8912).

#### Generated Files

- results/bootstrap_confidence_intervals_seed42.csv
- figures/bootstrap_confidence_intervals.png

#### Limitations

- Confidence intervals represent test-set sampling
  uncertainty for the seed 42 model.
- Variability across training seeds will be reported
  separately.
- Final RQ3 analysis remains pending until model
  selection and multi-seed evaluation are complete.

### ROC Curve Analysis — Completed (Seed 42)

- [x] Calculate ROC curves for all 14 diseases.
- [x] Generate individual disease ROC curves.
- [x] Calculate macro-average ROC curves for all six models.
- [x] Generate model ROC comparison.
- [x] Verify calculated AUC values against previous results.

#### Key Findings

- All 14 diseases achieved AUC values above 0.5.
- Emphysema and Cardiomegaly achieved the highest AUC.
- Infiltration achieved the lowest AUC.
- Improved Weighted BCE achieved the highest mean AUC
  of 0.8365 among the seed 42 experiments.
- Pretrained DenseNet models outperformed the randomly
  initialized DenseNet and Simple CNN.

#### Generated Files

- figures/individual_disease_roc_curves.png
- figures/model_roc_comparison.png

#### Limitations

- ROC comparisons currently represent seed 42 only.
- Multi-seed performance will be evaluated separately.
- Differences in AUC do not establish statistical
  significance.


### Improved Weighted BCE — Multi-Seed Results

| Seed | Best Epoch | Validation AUC | Test AUC | Rare AUC |
|---|---|---|---|---|
| 42 | 3 | 0.8388 | 0.8365 | 0.8634 |
| 123 | 6 | 0.8348 | 0.8284 | 0.8426 |
| 2026 | 3 | 0.8358 | 0.8336 | 0.8575 |

#### Preliminary Statistics

- Mean test AUC: 0.8328 +/- 0.0041
- Mean rare disease AUC: 0.8545 +/- 0.0107
- Mean validation AUC: 0.8365 +/- 0.0021
- All three required random seeds completed.
- Statistics use sample standard deviation and rounded
  results. Final statistics will be calculated from CSV files.

## 8. Ablation study

- [x] Pretraining: original pretrained BCE vs. DenseNet from scratch (seed 42)
- [x] Original class weighting: pretrained BCE vs. weighted BCE (seed 42)
- [x] Square-root weighting: improved BCE vs. improved weighted BCE (seed 42)
- [ ] Repeat controlled comparisons across additional seeds
- [ ] Summarize ablation results in a table or figure
- [ ] If time permits, isolate augmentation, regularization, scheduling and early stopping individually

The combined improved model comparison is not an isolated ablation of each improvement. Any unfinished ablations should be disclosed rather than reported as completed.

## 9. Final report checklist

- [ ] Title, authors and abstract (150–250 words)
- [ ] Introduction, motivation and research questions
- [ ] Related work (5–10 relevant papers, including CheXNet)
- [ ] Dataset description, preprocessing and patient-level split
- [ ] Model architecture and training pipeline diagram
- [ ] Experimental settings and reproducibility details
- [x] Simple baseline and strong baseline trained at least once
- [ ] Three seeds per method and mean/std results
- [ ] Final results tables and figures with error bars
- [ ] Ablation study
- [ ] Error analysis and difficult disease labels
- [ ] Discussion, limitations and conclusion
- [ ] Hardware and training time documentation
- [ ] Team contributions
- [ ] AI use statement
- [ ] Code and data availability
- [ ] Verify final report against professor's template and length requirements
- [ ] Push final code, CSV results, figures and documentation to GitHub
- [ ] Submit final deliverables

## 10. Next actions

1. Start the next training seed while working on visualizations and report writing.
2. Continue Part 16, Step 10: comparison with CheXNet.
3. Generate ROC curves and error analysis.
4. Continue Part 17, Step 9: additional full training runs.
5. Complete Part 17, Step 10: multi-seed statistical analysis.
6. Finalize the report and repository.

**Deadline risk:** Twelve main training runs remain. With the observed seed-42 durations, completing all runs serially before the deadline may be difficult. Prioritize consistent, controlled experiments, report writing in parallel, and transparent disclosure of any incomplete runs. Patience-6 and extra ablations are secondary to the main required experiments.

## 11. Repository status

- [x] Original training code, results and initial figures pushed to `training-experiments`
- [ ] Commit and push improved training code, new CSV results and updated figures (verify current Git status)
- [ ] Add this progress document to the repository
- [ ] Verify large checkpoints and prediction archives remain excluded from Git

## References

- Rajpurkar et al. (2017), [CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning](https://arxiv.org/abs/1711.05225).
- Dataset used: [chehablab/NIHChestXR](https://huggingface.co/datasets/chehablab/NIHChestXR).

