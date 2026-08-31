# Recommender Matrix-Driven Stacking SENet Framework

Reproducibility implementation for the manuscript:

**A Recommender Matrix-Driven Stacking SENet Framework for Predicting Purchase Decisions in E-Commerce**

This repository reproduces the computational pipeline described in the manuscript without hard-coding reported results. It implements deterministic preprocessing, review reliability screening, capsule-style latent representation, squeeze-and-excitation (SE) feature recalibration, out-of-fold stacked generalization, Harmony Search-assisted matrix factorization, baseline evaluation, ablation analysis, statistical testing, and paper-style result export.

## Scope

The implementation follows the manuscript workflow:

1. Amazon review data ingestion and schema validation.
2. Data cleaning, price normalization, categorical encoding, text features, and temporal features.
3. Reliability-aware review screening using:
   - rating/text polarity mismatch,
   - duplicate and near-duplicate text,
   - unusually short reviews,
   - duplicate user-item reviews,
   - burst posting behaviour,
   - repetitive reviewer templates.
4. Capsule-style feature grouping followed by SENet channel recalibration.
5. Five-model stacked generalization with out-of-fold meta-features.
6. Sparse user-item matrix factorization optimized by Harmony Search.
7. Top-K recommendation generation.
8. Evaluation using the manuscript metrics and additional recommender-system metrics.
9. Repeated-seed statistics, ablations, and reproducibility checks.

The code intentionally computes all metrics from model outputs. Values reported in the manuscript are **not embedded in the source code**.

## Flat repository layout

All files are stored at repository root:

- `README.md` — experiment guide and reviewer-facing reproducibility notes.
- `requirements.txt` — Python dependencies.
- `config.yaml` — complete experimental configuration.
- `DATASET.md` — dataset schema, split protocol, and leakage controls.
- `download_data.py` — local/Kaggle-compatible dataset acquisition helper.
- `prepare_data.py` — deterministic preprocessing and chronological splitting.
- `reliability_screening.py` — review reliability scoring.
- `capsule_senet.py` — capsule-style + SE feature refinement.
- `stacking_model.py` — leakage-resistant stacked generalization.
- `harmony_mf.py` — Harmony Search-assisted matrix factorization.
- `baselines.py` — reproducible baseline families.
- `train.py` — full proposed-model training pipeline.
- `evaluate.py` — metrics, repeated-run statistics, and result export.
- `ablation.py` — component-wise ablation analysis.
- `reproduce.py` — one-command end-to-end reproduction.
- `test_reproducibility.py` — deterministic and structural sanity checks.
- `CODE_AVAILABILITY.md` — manuscript-ready code availability wording.

No license file is included.

## Dataset

The manuscript cites an Amazon product review dataset hosted externally. The raw dataset is not redistributed here. See `DATASET.md` for the required fields and the accepted column aliases.

At minimum, the pipeline requires:

- user/customer identifier,
- product/item identifier,
- rating,
- review text.

Recommended fields:

- timestamp,
- category,
- price.

A compatible CSV can be supplied as:

```bash
python prepare_data.py --config config.yaml --input /path/to/amazon_reviews.csv
```

If the Kaggle command-line client is installed and configured, `download_data.py` can be used as a convenience helper.

## Experimental split

To remove the unresolved split placeholder from the manuscript and avoid future-to-past leakage, the default configuration uses a deterministic chronological split:

- 70% training,
- 15% validation,
- 15% testing.

Interactions are ordered by timestamp within each user where timestamps are available. When a timestamp is unavailable, the script falls back to a seeded global split and records that fallback in the metadata.

The same split files are reused across the proposed model, baselines, and ablations.

## Manuscript-linked hyperparameters

The default configuration exposes the principal parameters reported in the manuscript:

- latent dimension: 50,
- matrix-factorization regularization: 0.01,
- Harmony Memory Size: 100,
- Pitch Adjustment Rate: 0.20,
- maximum Harmony Search iterations: 500,
- convergence tolerance: 1e-5,
- number of stacking base learners: 5,
- neural learning rate: 0.01.

Additional Harmony Search parameters that were not fully specified in the manuscript are explicitly exposed in `config.yaml` rather than hidden in code. These values should be reported in the final revision if they are used for the submitted experiments.

## Installation

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Reproduce the complete pipeline

Place the dataset path in `config.yaml` or provide it through the command line:

```bash
python reproduce.py --config config.yaml --input /path/to/amazon_reviews.csv
```

The script performs preprocessing, reliability scoring, model training, baseline evaluation, ablations, repeated-run statistics, and result export.

For a fast reviewer smoke test:

```bash
python reproduce.py --config config.yaml --input /path/to/amazon_reviews.csv --smoke
```

Smoke mode reduces the sampled interactions, epochs, model sizes, and Harmony Search iterations while preserving the complete computational path.

## Train only the proposed method

```bash
python train.py --config config.yaml --input /path/to/amazon_reviews.csv
```

## Evaluate predictions

```bash
python evaluate.py --config config.yaml
```

## Run ablations

```bash
python ablation.py --config config.yaml --input /path/to/amazon_reviews.csv
```

## Run reproducibility tests

```bash
python test_reproducibility.py --config config.yaml
```

## Capsule SENet implementation

The manuscript uses the term **Capsule SENet** for a combined feature-refinement block. This repository operationalizes that description for structured e-commerce review features rather than treating review records as natural images.

The implementation performs:

1. dense projection of preprocessed review features,
2. formation of capsule groups,
3. vector squashing,
4. capsule interaction routing,
5. squeeze over capsule dimensions,
6. excitation through a bottleneck MLP,
7. sigmoid channel gates,
8. channel-wise recalibration,
9. pooled refined embeddings.

This preserves the manuscript's central idea: hierarchical feature representation followed by channel importance recalibration.

## Leakage-resistant stacking

The meta-learner is trained on **out-of-fold** base-model predictions. Predictions from samples used to fit a base learner are not reused as that learner's meta-features. This is essential for a defensible stacking experiment.

Default base learners:

1. Random Forest
2. Extra Trees
3. Gradient Boosting
4. Support Vector Machine
5. Logistic Regression

The meta-learner is regularized logistic regression.

## Harmony Search matrix factorization

The matrix-factorization stage operates on observed sparse interactions only. It never allocates a dense matrix with dimensions equal to every user × every product.

The optimization objective is:

```text
sum_observed (r_ui - u_u · v_i)^2
+ lambda * (||U||^2 + ||V||^2)
```

Harmony Search optimizes compact training controls and latent initialization/refinement. To keep the method computationally tractable on large e-commerce data, candidate harmonies encode factorization control variables and low-rank perturbation parameters rather than flattening millions of latent factors into a single harmony vector.

The search implements:

- Harmony Memory initialization,
- memory consideration,
- pitch adjustment,
- random selection,
- objective evaluation,
- replacement of the worst harmony,
- early stopping on objective tolerance.

## Review reliability score

Every review receives a score in [0,1]. The score is reduced by configurable penalties for suspicious behaviour. Reviews are not indiscriminately removed; the score is used as a sample weight and as an interaction confidence weight.

This implements the manuscript statement that suspicious reviews receive lower influence during downstream modeling.

## Evaluation metrics

The repository calculates the metrics described in the manuscript:

- Rand Index,
- Dunn Index,
- Accuracy,
- Error Rate,
- Mean Squared Error (reported as MSER-compatible MSE),
- Cross-Entropy Loss,
- Negative Log-Likelihood.

It also calculates recommendation-oriented metrics:

- MAE,
- RMSE,
- Precision@K,
- Recall@K,
- F1@K,
- HitRate@K,
- NDCG@K,
- MAP@K.

Accuracy is evaluated after converting ratings into a binary purchase/preference target using the configurable positive-rating threshold. The exact threshold is stored with each run.

## Statistical analysis

Repeated runs use explicit seeds from `config.yaml`. For the proposed method against each baseline, the evaluator reports:

- mean,
- standard deviation,
- 95% confidence interval,
- paired t-test where assumptions are reasonable,
- Wilcoxon signed-rank test as a non-parametric paired alternative,
- Cohen's d effect size,
- Holm-adjusted p-values across baseline comparisons.

This turns the manuscript's qualitative significance statement into an auditable analysis.

## Ablation study

`ablation.py` isolates the contribution of the main components:

- matrix factorization only,
- + Harmony Search,
- + stacking,
- + capsule representation,
- + SE recalibration,
- + reliability weighting,
- complete framework.

Additional switches permit removal of each component independently.

The purpose is to provide direct evidence for **why** the proposed framework improves performance, addressing reviewer requests for a more detailed explanation of the gains.

## Baselines

The repository includes reproducible baseline families that can be executed under the exact same data split.

Published methods named in the manuscript (IRSEL, AOAEDL-RS, ALS, PSO-BERT) may depend on author-specific code, unavailable tuning details, or domain-specific implementation choices. This repository does not falsely label a local approximation as an author's official implementation.

Where an exact external implementation is not available, results should be reported as:

- `Local-ALS`,
- `Local-Stacking`,
- `Local-TFIDF-SVM`,
- `Local-MF`,
- or another transparent implementation label.

Literature-reported values should remain clearly separated from locally reproduced results.

## Result files

By default, generated artifacts are written next to the code using the prefix configured in `config.yaml`. Typical outputs include:

```text
prepared_data.csv
split_metadata.json
reliability_summary.json
training_history.json
proposed_predictions.csv
proposed_metrics.json
baseline_metrics.csv
ablation_metrics.csv
statistical_tests.csv
paper_numeric_table.csv
```

These files are generated by the scripts and are therefore not committed as fabricated results.

## Reproducibility safeguards

- fixed random seeds,
- deterministic train/validation/test splits,
- train-only fitting of text vectorizers and scalers,
- out-of-fold stacking,
- explicit sample weighting,
- no dense full user-item matrix,
- no hard-coded manuscript metrics,
- configuration hash stored in every run,
- train/test overlap checks,
- repeated-run statistical reporting.

## Reviewer-facing interpretation of the performance gain

The proposed framework is expected to improve performance for distinct, testable reasons:

1. **Reliability weighting** suppresses noisy interactions before they influence representation learning and matrix reconstruction.
2. **Capsule-style grouping** preserves interactions among related review, rating, price, category, and temporal signals.
3. **SE recalibration** emphasizes informative feature channels and attenuates weak channels on a sample-dependent basis.
4. **Out-of-fold stacking** combines heterogeneous decision boundaries and reduces dependence on one learner's bias.
5. **Harmony Search** explores non-gradient control settings for matrix factorization and can improve reconstruction quality when conventional initialization is poor.
6. **Sparse low-rank modeling** estimates unobserved user-item preference from interaction structure rather than relying only on review text.

The ablation script quantifies these contributions instead of treating them as narrative claims.

## Archival DOI requirement

The manuscript's editorial instruction requires custom code to be deposited in a recognized DOI-assigning repository. After the GitHub repository has been checked:

1. create a versioned GitHub release,
2. archive that release in Zenodo,
3. obtain the persistent DOI,
4. insert the DOI into the manuscript's Code Availability section and/or Methods section,
5. keep the GitHub release tag and Zenodo record version aligned.

No DOI is fabricated in this repository.
