# Ethiopian Sentiment Analysis

An unsupervised sentiment-analysis project comparing K-Means, K-Medoids, and agglomerative hierarchical clustering on Ethiopian social-media comments.

## Run

```bash
uv sync
```

# Activate Python Enviroment
```bash
source .venv/bin/actibate
```

# To run the Python code
```bash
uv run python -m ethiopian_sentiment_analysis.pipeline
```

The pipeline cleans the raw CSV, applies TF-IDF, runs all three clustering methods, generates PCA coordinates, and writes results to `data/processed/`.

## Outputs

- `clustered_comments.csv`: cleaned comments with all cluster assignments
- `cluster_summary.csv`: cluster counts, percentages, dominant terms, metrics, and runtime
- `manual_annotations_template.csv`: 300-row manual sentiment annotation sample
- `pca_coordinates.csv`: 2D visualization coordinates
- `external_evaluation.csv`: ARI and NMI when `manual_annotations.csv` is supplied

## Manual evaluation

Copy `manual_annotations_template.csv` to `manual_annotations.csv`, replace `manual_label` values with `positive`, `negative`, or `neutral`, then rerun the pipeline.

See `reports/DATA_COLLECTION.md` for collection documentation and `reports/ANALYSIS_REPORT.md` for methodology and results.
