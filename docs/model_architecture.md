# Model architecture and evaluation

This is a five-stage academic recommendation pipeline. Source notebooks are the authoritative implementation; the following is an overview, not a substitute for the exact formulas and settings documented in their cells.

## Pipeline

1. Audit four CSV inputs, preserve identifiers and materialize chronological partitions.
2. Generate candidates from global popularity and customer repeat-purchase history (top 12 each, deduplicated), construct 58 predictors and fit preprocessing on training data only.
3. Fit supervised ranking/scoring models: logistic regression, histogram gradient boosting and LambdaRank.
4. Fit collaborative filtering models: gradient-descent matrix factorization and FunkSVD.
5. Compare on a common candidate universe (Track A); evaluate separate full-catalog MF retrieval diagnostics (Track B), select using temporal CV and generate top-12 predictions with popularity fallback.

## Algorithms

| Model | Main idea | Source |
| --- | --- | --- |
| Logistic regression | Sigmoid binary scoring; custom L-BFGS optimization | Notebook 03 |
| Histogram GBDT | Additive trees using histogram-based split statistics and gradient information | Notebook 03 |
| LambdaRank | Pairwise ranking gradients weighted by ranking metric changes | Notebook 03 |
| GD-MF | Learn user and item latent factors by gradient descent | Notebook 04 |
| FunkSVD | Learn latent factors and biases with stochastic gradient updates | Notebook 04 |

The project uses numerical and data-processing libraries; scikit-learn is used for preprocessing/metrics and a separate synthetic oracle, not the main model optimizers. Custom histogram GBDT is not a full LightGBM implementation (no GOSS/EFB).

## Evaluation

Temporal CV uses validation weeks 6, 7 and 8; historical holdout is week 9 (16-22 September 2020). Report eligible-customer MAP@12 separately from all-customer MAP@12 with fallback. AP@12 averages precision at relevant ranks using the ground-truth set, including relevant items outside the candidates. MAP@12 averages AP@12 across the evaluated population. The candidate universe limits attainable ranking performance.

The selected model is Histogram GBDT, based on mean eligible temporal CV MAP@12. The same model also has the highest observed eligible holdout MAP@12. Historical holdout is reused and is not an independent post-selection estimate. Paired bootstrap results are exploratory. Offline metrics are not Kaggle leaderboard scores.

See [results](../results/) and notebooks for exact implementation and experimental definitions.
