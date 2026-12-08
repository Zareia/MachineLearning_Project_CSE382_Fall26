![Faculty of Engineering, Ain Shams University](assets/college_logo.png)

# AIN SHAMS UNIVERSITY

## Faculty of Engineering

### CSE382 - Introduction to Machine Learning

Fall 2026

# Phase 2 Final Project Report

## City Hotel Booking Demand

Regression, Classification, Clustering, and End-to-End Application

**Submission date:** 18 December 2026

### Team members

| Name | Student ID | GitHub username |
| --- | --- | --- |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |

**Repository URL:** ______________________________

**Submitted commit SHA:** ________________________

<div style="page-break-after: always; break-after: page;"></div>

<!-- Cover ends here. Keep all team names on the cover above. -->

# Project overview and shared methodology

TODO: Describe the project objective, H2 dataset, EDA, cleaning, prediction points, features, common train/validation/test assignments, CV protocol, and selection metrics. Include relevant figures and dataset counts.

# Task 1: Linear Regression + K-Means

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### Linear Regression

Describe the baseline, preprocessing, searched settings, selection metric, and best configuration. Explain why the search is meaningful for this model.

| Version | Evaluation split / CV | MAE | MSE or RMSE | R2 | Training time |
| --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO |

Add final test rows only after model choices are frozen.

#### K-Means

Describe features, scaling, baseline settings, cluster-count search, optimization criterion, and best settings.

| Version | Population / sample size | Clusters | Silhouette | Davies-Bouldin | Training time |
| --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO |
| Optimized | TODO | TODO | TODO | TODO | TODO |

Add cluster sizes/profiles and a 2D plot. Explain what the segments mean and justify the chosen cluster count.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_1_`.

```markdown
![Describe the picture](assets/task_1_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_1_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.


# Task 2: KNN Regression + DBSCAN

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### KNN Regression

Describe features, scaling, baseline settings, search space, CV/selection metric, and best settings.

| Version | Evaluation split / CV | MAE | MSE or RMSE | R2 | Training time |
| --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO |

Add final test rows only after model choices are frozen.

#### DBSCAN

Describe features/scaling, baseline settings, search over eps/min_samples, optimization criteria, and best settings.

| Version | Population / sample size | Clusters | Noise % | Silhouette | Davies-Bouldin | Training time |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO | TODO |
| Optimized | TODO | TODO | TODO | TODO | TODO | TODO |

Explain noise exclusion, metric sampling, and any undefined scores. Add a 2D plot and interpret clusters and noise.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_2_`.

```markdown
![Describe the picture](assets/task_2_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_2_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.


# Task 3: XGBoost Regression + Classification

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### XGBoost Regression

Describe features/preprocessing, baseline settings, search space, CV/selection metric, and best settings.

| Version | Evaluation split / CV | MAE | MSE or RMSE | R2 | Training time |
| --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO |

#### XGBoost Classification

Describe features/preprocessing, baseline settings, search space, CV/selection metric, best settings, and classification threshold policy.

| Version | Evaluation split / CV | Accuracy | Precision | Recall | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Add confusion matrices, validation/CV details, and final test rows only after choices are frozen. Explain both models' gains, errors, limitations, and inference artifacts.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_3_`.

```markdown
![Describe the picture](assets/task_3_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_3_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.


# Task 4: Logistic Regression + LDA

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### Logistic Regression

Describe features/scaling, baseline settings, search space, CV/selection metric, best settings, and classification threshold policy.

| Version | Evaluation split / CV | Accuracy | Precision | Recall | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Add confusion matrices and final test rows only after choices are frozen.

#### Original vs PCA vs LDA

Coordinate PCA results with Task 6. Describe fitted transformations, number of components, shared splits, and tuning policy for each representation.

| Representation | Components / features | Evaluation split / CV | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- |
| Original | TODO | TODO | TODO | TODO | TODO |
| PCA | TODO | TODO | TODO | TODO | TODO |
| LDA | TODO | TODO | TODO | TODO | TODO |

Include the other classification metrics in linked result files. Explain how training-only fitting was enforced, why the dimensionality was chosen, and whether either transformation helped.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_4_`.

```markdown
![Describe the picture](assets/task_4_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_4_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.


# Task 5: Decision Tree Classification + Hierarchical Clustering

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### Decision Tree Classification

Describe features/preprocessing, baseline settings, search space, CV/selection metric, best settings, and classification threshold policy.

| Version | Evaluation split / CV | Accuracy | Precision | Recall | F1 | ROC-AUC / PR-AUC | Training time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Tuned | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Add confusion matrices and final test rows only after choices are frozen.

#### Agglomerative Clustering

Describe features/scaling, sampling method and saved row identifiers, linkage/distance choices, cluster-count search, optimization criterion, and best settings.

| Version | Population / sample size | Clusters | Silhouette | Davies-Bouldin | Training time |
| --- | --- | --- | --- | --- | --- |
| Baseline | TODO | TODO | TODO | TODO | TODO |
| Optimized | TODO | TODO | TODO | TODO | TODO |

Add cluster profiles, a 2D plot, and a dendrogram where practical. Justify sampling and explain limits when comparing against algorithms run on different populations.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_5_`.

```markdown
![Describe the picture](assets/task_5_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_5_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.


# Task 6: PCA + Application

### 1. Objective and implementation

TODO: Explain what you implemented, the relevant prediction/analysis point, and the source files.

### 2. Methods and results

#### PCA experiments

Name at least two supervised models, including Logistic Regression with Task 4. Describe numerical preparation, training/CV-only fitting, retained components, explained variance, and tuning policy with/without PCA.

| Model | Representation | Components / features | Explained variance | Evaluation split / CV | Selection metric and score | Training time |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Original | TODO | N/A | TODO | TODO | TODO |
| Logistic Regression | PCA | TODO | TODO | TODO | TODO | TODO |
| TODO second model | Original | TODO | N/A | TODO | TODO | TODO |
| TODO second model | PCA | TODO | TODO | TODO | TODO | TODO |

Link full task-specific metrics and figures. Explain the retained-component choice and tradeoffs. Link Task 4's original/PCA/LDA comparison.

#### Application and inference

Describe the interface, architecture, raw input schema, saved artifact locations, and how preprocessing and prediction are connected. Identify deployed models after selection is complete.

| Capability | Actual command / screen | Evidence / result |
| --- | --- | --- |
| Dataset information and analysis | TODO | TODO |
| Train or load saved models | TODO | TODO |
| Model comparisons and tuning results | TODO | TODO |
| ADR prediction | TODO | TODO |
| Cancellation prediction | TODO | TODO |
| Clustering analysis | TODO | TODO |
| Selected models and evaluation | TODO | TODO |

Document startup without retraining, input validation, missing-artifact handling, and a fresh-machine reproduction check. Include example inputs and actual outputs only after verification.

### 3. Interpretation and leakage checks

TODO: Explain results, baseline-versus-tuned changes, errors/limitations, feature availability, preprocessing fit boundaries, and test-set history. For clustering, explain how outcome labels were excluded from optimization.

### Pictures, figures, and attachments

Add your plots, confusion matrices, cluster visualizations, application screenshots, or other relevant evidence here. Repeat the example for as many figures as needed. Put files in `reports/phase2/assets/` and use filenames starting with `task_6_`.

```markdown
![Describe the picture](assets/task_6_your_figure.png)

Figure TODO. Caption explaining what this figure shows and why it matters.

[Supporting results or attachment](assets/task_6_your_attachment.csv)
```

Replace the example filenames with real files and move the Markdown outside this code block to display the pictures. Attachments linked here remain separate files; they are not embedded in the PDF.

### 4. Reproduce and integrate

```bash
# Replace with the exact commands that work from the repository root.
# TODO: training / tuning / evaluation / inference or clustering commands
```

- Code files: TODO
- Result tables and figures: TODO (use relative links to actual files)
- Saved artifacts and regeneration command, where applicable: TODO
- Application inputs, outputs, and integration notes: TODO

### 5. Contribution

TODO: Summarize your own implementation and checks; link relevant commits/PRs. Note collaborators where work overlaps.

# Combined comparison and final model selection

TODO: Combine all baseline/tuned results under the shared protocol. Justify the deployed regression and classification models using validation/CV evidence. Report final test results separately. Summarize clustering comparisons and any population differences.

# Leakage audit

TODO: Cover feature availability, direct/indirect leakage, preprocessing and dimensionality-reduction fitting, CV/tuning boundaries, clustering outcome exclusion, and final test history across all tasks.

# Conclusions and limitations

TODO: Summarize findings, limitations, and useful next steps supported by the experiments.

# Setup and reproduction

TODO: Provide the environment/dependencies, exact training/evaluation commands, artifact regeneration commands, and application startup/demo steps.

# References

TODO: Cite the dataset publication and sources actually used.
