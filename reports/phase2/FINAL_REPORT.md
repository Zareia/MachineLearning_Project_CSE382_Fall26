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
| Menna Hatem | 23P0022 | mennahatem1306-sys |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |
| ______________________________ | __________________ | __________________ |

**Repository URL:** https://github.com/Zareia/MachineLearning_Project_CSE382_Fall26

**Submitted commit SHA:** ________________________

<div style="page-break-after: always; break-after: page;"></div>

<!-- Cover ends here. Keep all team names on the cover above. -->

# Project overview and shared methodology

TODO: Describe the project objective, H2 dataset, EDA, cleaning, prediction points, features, common train/validation/test assignments, CV protocol, and selection metrics. Include relevant figures and dataset counts.

# Task 1: Linear Regression + K-Means

**Owner: Menna Hatem | ID: 23P0022 | GitHub: mennahatem1306-sys**

Package date: 12 December 2026.

### 1. Objective and implementation

This package predicts Average Daily Rate (ADR) with Linear Regression and discovers booking segments with K-Means. ADR is the numerical target, defined in the source as lodging transactions divided by staying nights. It is not automatically the initially quoted room price [1]. The regression model remains scikit-learn LinearRegression throughout; Ridge is not substituted as a tuned version of the same estimator.

The code adopts the reusable team policy in src/preprocessing/booking.py and the test-first split from src/evaluation/xgb_baseline.py. Its saved source-row and CV assignments were verified to match outputs/xgb_regression_splits.csv exactly. This is an executable common-protocol proposal; no later WhatsApp agreement was available to verify. Other owners must check compatibility before the combined ranking.

The initial booking-creation claim is not supported by the available snapshot. The dataset authors generally reconstructed fields relative to the day before arrival [1]. This package is therefore an exploratory pre-arrival estimate of eventual ADR, with remaining per-field availability assumptions. It does not establish leakage-free performance at booking creation. Canceled bookings also require care because a common pre-arrival operational state may not exist for bookings already canceled. No result is presented as a verified live booking-time forecast.

### 2. Shared population, inputs and evaluation

H2 contains 79,330 source rows. The existing team loader trims category whitespace, excludes two Undefined market-segment rows, then two remaining Undefined channel rows, and excludes 390 rows with Adults <= 0. The retained population is 78,936. These eligibility rules restrict coverage; they do not prove the excluded records were errors. ADR zeros and the extreme value 5,400 remain. No target-based clipping or deletion is applied. There are 25,885 exact duplicate rows in the retained population.

Regression reserves 11,841 test rows first, then separates 55,254 training and 11,841 validation rows. Random seed is 42. Five-fold shuffled KFold operates only on training rows. The final holdout is excluded from preprocessing fits, search and selection; both predeclared model versions are scored once after a selection manifest is frozen. Subsequent final-evaluation commands return the recorded ledger instead of rescoring.

Regression uses 20 raw source inputs: LeadTime, ArrivalDateMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, Country, MarketSegment, DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType, Agent, Company, CustomerType, RequiredCarParkingSpaces, and TotalOfSpecialRequests. The reusable transformer derives TotalGuests, IsFamily, hasCompany, hasAgent and TotalNights. Raw child/baby, stay-duration and agency/company columns are replaced at the estimator by these derived quantities, matching the reusable team policy.

Country is grouped into the ten most frequent training categories and Other. Numerical inputs use training-median imputation and StandardScaler. Categories use constant Missing imputation and one-hot encoding with unknown-category handling. Agency/company NULL is represented through absence indicators. Country grouping, imputation, encoding and scaling are fitted inside each CV training fold, not on the complete dataset. No PCA is fitted for regression in this package; the PCA owner can reuse the same training splits and model interface.

### 3. Linear Regression: baseline, search and results

The baseline uses fit_intercept=True and no rare-category pooling. GridSearchCV evaluates six pipeline configurations: fit_intercept in [True, False], crossed with OneHotEncoder min_frequency in [None, 0.005, 0.01]. This is 30 training-fold fits plus refitting, selected by minimum mean CV MAE. Pooling changes the representation of rare categories; intercept fitting changes the linear parameterization. Redundant one-hot columns can make some intercept alternatives nearly equivalent. Default fitting alone is not claimed as tuning.

The best parameters are fit_intercept=True and min_frequency=0.005. The tuned model was frozen before the holdout pass. CV MAE is 18.61721314 for the baseline and 18.61721189 for the best search result. This microscopic difference has no practical significance: the search did not materially improve prediction. Further claims of gains are not justified.

| version | evaluation | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| baseline | validation | 18.3595 | 25.4034 | 0.5744 |
| tuned | validation | 18.3595 | 25.4034 | 0.5744 |
| baseline | training_cv_mean | 18.6172 | 31.7631 | 0.4997 |
| tuned | training_cv_mean | 18.6172 | 31.7631 | 0.4997 |
| baseline | final_test | 18.3549 | 25.3561 | 0.5903 |
| tuned | final_test | 18.3549 | 25.3561 | 0.5903 |

Full MSE, fold scores and CV sample standard deviations (ddof=1) are saved in the result CSVs. Recorded baseline fitting took 0.396 seconds, best-model refitting 0.484 seconds, and the full search/refit 12.17 seconds on this machine. CV fits are recorded in the search CSV; timings are not universal performance guarantees.

![Linear Regression validation results](assets/task_1_linear_validation.png)

Figure 1. Baseline and tuned validation predictions over the full ADR range, with error comparison. The isolated high target is retained. The plot is descriptive and was not used to change the frozen configuration. Linear Regression may output negative ADR; outputs are not silently clipped.

### 4. K-Means: baseline, optimization and interpretation

K-Means uses all 78,936 eligible bookings. Inputs are LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Children and Babies: the same six source features as the committed DBSCAN baseline. ADR, cancellation labels, final statuses, status dates and other later outcome fields are excluded from fitting and selection. Median imputation and StandardScaler are fitted on the full clustering population because this is descriptive unsupervised segmentation, not supervised holdout evaluation.

The baseline uses k=3, k-means++ initialization, n_init=10, Lloyd iterations and seed 42. Optimization evaluates k=2 through 8 and initialization in [k-means++, random], with n_init=10 and the same seed: 14 unique configurations. Every candidate fits the full population. Silhouette is calculated on one fixed seeded sample of 2,000 rows, whose source IDs are saved. Davies-Bouldin, inertia and cluster sizes use all fitted rows. No noise points are excluded because K-Means assigns every row.

Selection maximizes sampled silhouette among solutions whose smallest cluster holds at least 1% of the full population. Davies-Bouldin breaks ties. This declared size constraint favors interpretable broad segments and may exclude genuinely small groups; it is not an error-detection rule. No supervised outcome is used to choose parameters. The winner is k=2, init=k-means++, n_init=10.

| version | population | n_clusters | silhouette | davies_bouldin | fit_seconds |
| --- | --- | --- | --- | --- | --- |
| baseline | 78936 | 3 | 0.2816 | 1.3022 | 0.3135 |
| optimized | 78936 | 2 | 0.4261 | 1.0851 | 0.2145 |

The search took 3.30 seconds including metric calculations. Higher silhouette and lower Davies-Bouldin support the selected two-cluster solution under this representation and search. Inertia is also shown as an elbow diagnostic, but it naturally decreases with more clusters and is not the sole selection criterion. All candidates and eligibility decisions are recorded.

| Cluster | Bookings | Fraction | Lead days | Nights | Adults | Children | Babies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 74051 | 0.9381 | 111.4863 | 2.9497 | 1.8533 | 0.0000 | 0.0040 |
| 1 | 4885 | 0.0619 | 85.0045 | 3.3312 | 1.9636 | 1.3910 | 0.0186 |

Profiles use means in original units. Cluster 0 contains 74,051 bookings (93.81%), with no recorded children and about 2.95 nights. Cluster 1 contains 4,885 bookings (6.19%), averaging 1.39 children, 3.37 total guests and 3.33 nights; it is a reasonable family-with-children description. This is descriptive interpretation rather than a verified customer taxonomy. Standardized rare count variables and retained duplicates can strongly influence the separation.

![K-Means search and sizes](assets/task_1_kmeans_search_sizes.png)

Figure 2. Silhouette search, full-population inertia, and optimized cluster sizes. Eligibility is governed by the saved 1% minimum-size rule; a high score alone is insufficient.

![K-Means PCA visualization](assets/task_1_kmeans_pca.png)

Figure 3. Two-dimensional PCA view of a fixed random sample of 8,000 bookings; black crosses indicate projected centroids. K-Means fits the full six-dimensional representation, not the plotted projection. The first two components retain 40.01% of standardized variance, so visual overlap does not fully characterize the original space. Cluster IDs are arbitrary labels. This unsupervised visualization does not satisfy the separate supervised PCA comparison requirement assigned to Task 6.

### 5. Leakage audit, test history and limitations

The target ADR, IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList and DepositType do not enter the regression estimator. DepositType is payment-derived rather than a verified original deposit policy. Calendar fields omitted by the reused transformer are feature-policy decisions, not inherently leakage. Remaining inputs still require availability checks at the intended operating point.

Duplicate records are retained to match the team loader. Exact raw-predictor combinations overlap between training and 4,937 validation rows, and between training and 4,862 reserved-test rows. Random row CV can share related bookings too. Scores may therefore be optimistic and are not a temporal generalization estimate. Older KNN results use different features, population and grouping, so they cannot be ranked directly against these results. Outcome-free grouping and chronological sensitivity experiments would be useful future checks under an agreed protocol.

The final evaluation ledger was written only after current model choices were frozen and artifact/data/split hashes recorded. Legacy repository scripts contain test evaluation code; whether they had previously been run is unknown. Accordingly, the holdout is not claimed to be a freshly blinded team test set. After the current pass, it must not be used to select revised settings. The model remains trained on the training partition; no post-test refit or model change was performed.

### 6. Reproduce and integrate

The published outputs include a final-evaluation ledger, so a new reproduction uses a distinct run directory rather than overwriting that ledger. From the repository root after installing requirements.txt:

```bash
python -m pytest -q
python main.py task1 --run-dir outputs/task1_reproduction
python main.py task1 --component final-test --run-dir outputs/task1_reproduction
python main.py predict --task regression --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
python main.py predict --task clustering --input examples/task1_bookings.json --run-dir outputs/task1_reproduction
```

The final-test command is a final measurement after the declared choices are fixed, not an invitation to retune after inspecting its results. A repeated reproduction is not a new blind evaluation.

Development code: src/regression/linear_phase2.py, src/clustering/kmeans_phase2.py and src/evaluation/task1_protocol.py. Inference: src/inference/task1.py. Settings: configs/phase2_task1.yaml. Results: outputs/task1/tables; figures: outputs/task1/figures and this report's assets. Fitted pipelines are in artifacts/task1 and excluded from Git/submission ZIP; reproduction artifacts use artifacts/task1_reproduction. Saved regression inference takes the raw 20-column schema, including null for unknown values; clustering requires the six numeric inputs. Full schema and integration instructions are in TASK1_HANDOVER.md.

Both pipelines accept a DataFrame/list of booking objects and return ADR predictions or integer cluster labels. Reloaded artifacts reproduced recorded validation predictions and cluster assignments on three examples, without calling fit. ADR outputs are rate units, not total stay prices. Cluster IDs have meaning only with the saved model's profiles.

### 7. Contribution and remaining team work

Menna Hatem's Task 1 package includes the Linear Regression baseline and tuning, full-population K-Means search and profiling, saved-artifact inference, tests, result tables, figures and this report section, developed with AI assistance. It reuses the team's booking preprocessing and existing evaluation protocol; those shared components are not claimed as newly authored Task 1 work. All 34 checks passed in the completed package review, and saved-artifact smoke checks passed. The report must be read and understood by the owner before the individual discussion.

Other owners remain responsible for their model families, supervised PCA/LDA comparisons and the full application. The team still needs to confirm common policies, assemble the combined comparison, choose deployed models, fill other report sections and cover details, and submit the final ZIP. Menna's student ID was supplied by the owner; other members' details remain for the team to complete.

### References

[1] Antonio, N., de Almeida, A., and Nunes, L. Hotel booking demand datasets. Data in Brief, 22 (2019), 41-49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/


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
