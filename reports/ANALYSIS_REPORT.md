# Analysis Report

## 1. Objective

The project applies unsupervised clustering to Ethiopian YouTube comments and compares K-Means, K-Medoids, and agglomerative hierarchical clustering using three clusters.

## 2. Dataset status

The combined raw file contains 772 comments from EBC, Fana Television, and Fana Entertainment. After duplicate removal and TF-IDF zero-vector filtering, 612 comments remain usable. This is not yet sufficient for the assignment's 5,000-comment requirement.

## 3. Preprocessing

The pipeline removes duplicate comment IDs and text, normalizes case and whitespace, removes URLs and symbols, identifies a basic language category, removes English stop words, and creates word/bi-gram TF-IDF features with `min_df=2` and `max_df=0.95`. Amharic, Afaan Oromo, and mixed-language comments require a more complete language-specific tokenization pipeline for final work.

## 4. Clustering methods

- K-Means: Euclidean clustering of TF-IDF vectors, 20 initializations, random state 42.
- K-Medoids: cosine-distance PAM-style implementation with actual comment medoids.
- Hierarchical: agglomerative average linkage with cosine distance.

All methods were configured for exactly three clusters.

## 5. Internal evaluation

Generated cluster metrics are in `data/processed/cluster_summary.csv`. K-Means achieved the lowest Davies-Bouldin score of 5.0982, and hierarchical clustering achieved the highest silhouette score of 0.010390. These low silhouette values indicate weak separation in the current sparse TF-IDF feature space. The extremely uneven hierarchical and K-medoids distributions also show that dominant clusters are not yet meaningful sentiment categories.

## 6. Cluster interpretation

The pipeline does not assign Positive, Negative, or Neutral labels automatically. Each cluster must be interpreted from representative comments and dominant terms. Manually label 300 comments using `data/processed/manual_annotations_template.csv`; copy the completed file to `manual_annotations.csv` and rerun to calculate ARI and NMI.

## 7. Dataset and methodological limitations

The current data has only 772 comments, limited source diversity, repeated phrases, mixed languages, and many comments too short or generic for reliable sentiment extraction. The preprocessing cannot reliably handle Amharic morphology, sarcasm, slang, code-switching, mixed sentiment, or context-dependent meaning. The clusters are currently topic- and common-word-heavy rather than demonstrably sentiment-separated.

## 8. Required next work

1. Collect at least 5,000 comments from at least three independent channels or sources.
2. Remove duplicate comments and spam at a stricter level.
3. Add language-specific stop words and morphological normalization.
4. Manually annotate a representative sample and retain annotator disagreement cases.
5. Run ARI and NMI against the completed ground-truth file.
6. Add source-period comparisons and cluster visualizations to the report.
