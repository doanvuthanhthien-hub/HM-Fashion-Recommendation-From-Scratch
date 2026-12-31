# H&M Fashion Recommendation | Machine Learning From Scratch

An academic team project (Group 13) implementing a large-scale personalized fashion recommendation pipeline with five custom machine learning algorithms. The goal is to rank candidate fashion products and recommend 12 items per customer.

## Highlights

- 31,788,324 transactions, 1,371,980 customers and 105,542 products.
- Temporal data partitioning, candidate generation and 58 engineered predictors.
- Five custom models: Logistic Regression (L-BFGS), Histogram GBDT, LambdaRank, Gradient Descent Matrix Factorization and FunkSVD.
- Temporal cross-validation, historical holdout, MAP@12 and paired bootstrap analysis.
- Notebook-based pipeline with explicit input and output contracts.

## Architecture

```mermaid
flowchart TD
    A[01 Data preprocessing] --> B[02 Candidate and feature engineering]
    B --> C[03 LR / GBDT / LambdaRank]
    B --> D[04 GD-MF / FunkSVD]
    A --> D
    C --> E[05 Evaluation and submission]
    D --> E
```

Read the [architecture overview](docs/model_architecture.md) for model and evaluation details.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| [01](01_Data_Preprocessing.ipynb) | Audit and partition raw data |
| [02](02_Candidate_Feature_Engineering.ipynb) | Candidate generation and temporal feature engineering |
| [03](03_Model_Training_Evaluation.ipynb) | Custom supervised models |
| [04](04_Matrix_Factorization.ipynb) | Custom matrix factorization |
| [05](05_Evaluation_And_Submission.ipynb) | Comparative evaluation and final predictions |

## Results

Recorded full-data experiment; eligible customers, common candidate universe (Track A).

| Model | Mean CV MAP@12 | Historical holdout MAP@12 |
| --- | ---: | ---: |
| Histogram GBDT | 0.015095 | 0.015854 |
| Logistic Regression | 0.014802 | 0.015477 |
| LambdaRank | 0.014898 | 0.015369 |
| GD-MF | 0.002475 | 0.002719 |
| FunkSVD | 0.002490 | 0.002531 |

![Eligible holdout MAP@12](results/figures/eligible_map12.png)

Histogram GBDT was selected by mean temporal CV MAP@12 (weeks 6-8). Holdout week 9 was used for evaluation. The selected model achieved all-customer MAP@12 with fallback of 0.001180; the global-only baseline was 0.000440. See [aggregate results](results/) for the original metrics, CV, resource measurements and bootstrap analysis.

## Reproduce locally

1. Download the official [Kaggle H&M competition dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) after accepting the rules. See [data setup](data/README.md).
2. Use Python 3.14 on Windows (the original project environment). From the repository root:

   ```powershell
   py -3.14 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m jupyter notebook
   ```

3. Run notebooks 01 through 05 sequentially, using a fresh kernel for each. Keep the working directory at the repository root. Full-data runs require substantial RAM, disk space (the notebook 03 check requires at least 30 GB free) and compute time. Generated files are written to outputs/ and excluded from Git.

The notebook sources are preserved from the academic project; saved cell outputs have been cleared to avoid publishing raw data and local paths. Aggregate results come from the recorded experiment, not a new run of this public package. The notebooks contain Vietnamese technical notes. Cross-platform execution and fresh reproduction of this export have not been tested.

## Scope and limitations

- The candidate set constrains recommendation recall; fallback covers customers outside the eligible candidate population.
- The historical holdout is not an independent external test or a Kaggle leaderboard score.
- Resource measurements have different instrumentation scopes and are not controlled speed benchmarks.
- Custom Histogram GBDT is not a complete reproduction of LightGBM.
- Raw data, product images, model weights, customer-level results, classroom demo and presentation are intentionally excluded.

## Attribution

Academic team project, Group 13. Dataset: H&M Personalized Fashion Recommendations, Kaggle. This portfolio presents the team implementation and results; it does not assert sole authorship. Dataset use is subject to the competition rules.
