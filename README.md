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

# Run the Python code
```bash
uv run python -m ethiopian_sentiment_analysis.pipeline
```

The pipeline cleans the raw CSV, applies TF-IDF, runs all three clustering methods, generates PCA coordinates, and writes results to `data/processed/`.

## Google Colab

The notebooks include an **Open in Colab** link and a setup cell that clones this repository and configures the data paths. Open and run the notebooks in order:

1. [Data collection](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/01_data_collection.ipynb)
2. [Data exploration](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/02_data_exploration.ipynb)
3. [Text preprocessing](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/03_text_preprocessing.ipynb)
4. [TF-IDF](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/04_tfidf.ipynb)
5. [K-Means](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/05_kmeans.ipynb)
6. [K-Medoids](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/06_kmedoids.ipynb)
7. [Hierarchical clustering](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/07_hierarchical.ipynb)
8. [Evaluation and Python pipeline](https://colab.research.google.com/github/Deraraf/ethiopian-sentiment-analysis/blob/main/notebooks/08_evaluation.ipynb)

To collect comments from YouTube, add `YOUTUBE_API_KEY` under **Colab > Secrets** and enable notebook access. Collection is skipped when the secret is not set; the existing CSV is preserved. The full Python pipeline is also run from the final notebook.

## Outputs

- `clustered_comments.csv`: cleaned comments with all cluster assignments
- `cluster_summary.csv`: cluster counts, percentages, dominant terms, metrics, and runtime
- `manual_annotations_template.csv`: 300-row manual sentiment annotation sample
- `pca_coordinates.csv`: 2D visualization coordinates
- `external_evaluation.csv`: ARI and NMI when `manual_annotations.csv` is supplied

## Manual evaluation

Copy `manual_annotations_template.csv` to `manual_annotations.csv`, replace `manual_label` values with `positive`, `negative`, or `neutral`, then rerun the pipeline.

See `reports/DATA_COLLECTION.md` for collection documentation and `reports/ANALYSIS_REPORT.md` for methodology and results.
