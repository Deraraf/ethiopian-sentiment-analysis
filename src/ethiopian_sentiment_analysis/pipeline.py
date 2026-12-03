from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import normalize


RANDOM_STATE = 42
N_CLUSTERS = 3
ANNOTATION_SAMPLE_SIZE = 300
SILHOUETTE_SAMPLE_SIZE = 1000
SVD_COMPONENTS = 100

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")

AMHARIC_SCRIPT_RE = re.compile(r"[\u1200-\u137F]")

ENGLISH_WORDS = {
    "the",
    "is",
    "are",
    "was",
    "were",
    "this",
    "that",
    "and",
    "but",
    "for",
    "with",
    "you",
    "your",
    "they",
    "have",
    "has",
    "good",
    "bad",
    "love",
    "thank",
    "amazing",
    "beautiful",
    "great",
    "not",
    "very",
}


def normalize_text(text: str) -> str:
    """Remove URLs and normalize whitespace without modifying raw comments."""
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()

    return text


def identify_language(text: str) -> str:
    """
    Rough language estimate.
    Ethiopic script alone cannot reliably distinguish Amharic,
    Afaan Oromo, and Tigrinya.
    """
    if pd.isna(text):
        return "Undetermined"

    text = str(text)

    if AMHARIC_SCRIPT_RE.search(text):
        return "Ethiopic script (language needs verification)"

    words = set(re.findall(r"[a-z]+", text.lower()))

    if words.intersection(ENGLISH_WORDS):
        return "English (probable)"

    return "Afaan Oromo/Other (unverified)"


def load_and_prepare(raw_path: Path):
    print("\n1. Loading raw dataset...")

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_path}")

    df = pd.read_csv(raw_path)

    required_columns = [
        "comment_id",
        "comment_text",
        "source",
        "date",
        "platform",
        "post_id",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("Raw rows:", len(df))

    # Remove duplicate records by ID, not repeated comment text.
    df = df.drop_duplicates(subset=["comment_id"]).copy()
    print("After duplicate ID removal:", len(df))

    # Remove empty comments.
    df = df[
        df["comment_text"].notna() & df["comment_text"].astype(str).str.strip().ne("")
    ].copy()

    print("After empty comment removal:", len(df))

    # Keep the original comment_text unchanged.
    df["language"] = df["comment_text"].map(identify_language)
    df["clean_text"] = df["comment_text"].map(normalize_text)

    # Remove extremely short cleaned text.
    df = df[df["clean_text"].str.len() >= 2].copy()

    print("After text cleaning:", len(df))

    # TF-IDF representation.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=20000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )

    X = sparse.csr_matrix(
        vectorizer.fit_transform(df["clean_text"])
    )

    # Remove rows that contain no usable TF-IDF features.
    nonzero = np.asarray(X.getnnz(axis=1)).ravel() > 0

    df = df.loc[nonzero].reset_index(drop=True)
    X = X[nonzero, :]

    print("After TF-IDF filtering:", len(df))
    print("TF-IDF matrix shape:", X.shape)

    if len(df) < N_CLUSTERS:
        raise ValueError("Not enough comments to create three clusters.")

    if X.shape[1] < 3:
        raise ValueError("Not enough TF-IDF features for dimensionality reduction.")

    return df, X, vectorizer


def reduce_dimensions(X):
    """Reduce sparse TF-IDF features to a manageable dense representation."""

    n_components = min(
        SVD_COMPONENTS,
        X.shape[0] - 1,
        X.shape[1] - 1,
    )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=RANDOM_STATE,
    )

    X_reduced = svd.fit_transform(X)

    # Normalize the reduced representations.
    X_reduced = normalize(X_reduced, norm="l2")

    print("\n2. Dimensionality reduction")
    print("Reduced shape:", X_reduced.shape)
    print(
        "Explained variance:",
        round(float(svd.explained_variance_ratio_.sum()), 4),
    )

    return X_reduced, svd


def k_medoids(X, k=3, max_iter=30):
    """
    Basic K-Medoids using cosine distance.

    Returns cluster labels and medoid indices.
    """
    n_samples = X.shape[0]

    rng = np.random.default_rng(RANDOM_STATE)

    medoids = rng.choice(
        n_samples,
        size=k,
        replace=False,
    )

    # Pairwise cosine distance matrix.
    distances = pairwise_distances(
        X,
        metric="cosine",
    )

    distances = np.nan_to_num(
        distances,
        nan=1.0,
        posinf=1.0,
        neginf=0.0,
    )

    for _ in range(max_iter):
        labels = np.argmin(
            distances[:, medoids],
            axis=1,
        )

        new_medoids = medoids.copy()

        for cluster in range(k):
            members = np.flatnonzero(labels == cluster)

            if len(members) == 0:
                continue

            # Select the member with the smallest
            # total distance to other cluster members.
            intra_distances = distances[np.ix_(members, members)]

            total_distances = intra_distances.sum(axis=1)

            new_medoids[cluster] = members[np.argmin(total_distances)]

        if np.array_equal(new_medoids, medoids):
            break

        medoids = new_medoids

    labels = np.argmin(
        distances[:, medoids],
        axis=1,
    )

    return labels, medoids


def calculate_metrics(X, labels):
    """Calculate clustering quality metrics."""

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        len(labels),
    )

    return {
        "silhouette": silhouette_score(
            X,
            labels,
            sample_size=sample_size,
            random_state=RANDOM_STATE,
        ),
        "davies_bouldin": davies_bouldin_score(
            X,
            labels,
        ),
        "calinski_harabasz": calinski_harabasz_score(
            X,
            labels,
        ),
    }


def get_top_terms(vectorizer, X, labels, n_terms=15):
    """Find the most representative TF-IDF terms in each cluster."""

    terms = np.array(vectorizer.get_feature_names_out())

    results = {}

    for cluster in sorted(np.unique(labels)):
        cluster_matrix = X[labels == cluster]

        mean_scores = np.asarray(cluster_matrix.mean(axis=0)).ravel()

        top_indices = np.argsort(mean_scores)[::-1][:n_terms]

        results[int(cluster)] = terms[top_indices].tolist()

    return results


def create_annotation_template(df, output_dir):
    """
    Create the annotation template once.
    Do not overwrite an existing template or completed annotations.
    """

    template_path = output_dir / "manual_annotations_template.csv"

    if template_path.exists():
        print("\nExisting annotation template preserved.")
        return

    sample_size = min(
        ANNOTATION_SAMPLE_SIZE,
        len(df),
    )

    # Sample across sources where possible.
    sample = df.groupby("source", group_keys=False).apply(
        lambda group: group.sample(
            n=max(
                1,
                round(sample_size * len(group) / len(df)),
            ),
            random_state=RANDOM_STATE,
        ),
        include_groups=True,
    )

    # Keep the requested number of rows.
    if len(sample) > sample_size:
        sample = sample.sample(
            n=sample_size,
            random_state=RANDOM_STATE,
        )

    columns = [
        "comment_id",
        "comment_text",
        "source",
        "date",
        "platform",
        "post_id",
        "language",
    ]

    sample[columns].copy().assign(manual_label="").to_csv(
        template_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("Created:", template_path)


def evaluate_manual_labels(df, predictions, timings, output_dir):
    """Compare reviewed sentiment labels with cluster assignments."""

    manual_path = output_dir / "manual_annotations.csv"

    if not manual_path.exists():
        print("\nNo manual_annotations.csv found.")
        print("Copy the template and fill in manual_label to evaluate.")
        return

    manual = pd.read_csv(manual_path)

    required = {"comment_id", "manual_label"}

    if not required.issubset(manual.columns):
        print("Manual annotation file is missing required columns.")
        return

    manual["manual_label"] = manual["manual_label"].astype(str).str.strip().str.lower()

    valid_labels = {"positive", "negative", "neutral"}

    manual = manual[manual["manual_label"].isin(valid_labels)].copy()

    merged = df.merge(
        manual[["comment_id", "manual_label"]],
        on="comment_id",
        how="inner",
        validate="one_to_one",
    )

    print("\nManual labels matched:", len(merged))

    if len(merged) == 0:
        print("No matching manually labelled comments.")
        return

    evaluation_rows = []
    sentiment_rows = []

    for method, labels in predictions.items():
        predicted = merged[f"cluster_{method}"].to_numpy()

        truth = merged["manual_label"].to_numpy()

        evaluation_rows.append(
            {
                "method": method,
                "ari": adjusted_rand_score(truth, predicted),
                "nmi": normalized_mutual_info_score(truth, predicted),
                "runtime_seconds": timings[method],
                "annotated_count": len(merged),
            }
        )

        cross_tab = pd.crosstab(
            merged[f"cluster_{method}"],
            merged["manual_label"],
        )

        cross_tab["method"] = method
        cross_tab["cluster"] = cross_tab.index

        sentiment_rows.append(cross_tab.reset_index(drop=True))

    pd.DataFrame(evaluation_rows).to_csv(
        output_dir / "external_evaluation.csv",
        index=False,
    )

    pd.concat(
        sentiment_rows,
        ignore_index=True,
    ).to_csv(
        output_dir / "sentiment_by_cluster.csv",
        index=False,
    )

    print("Saved manual evaluation results.")


def run_pipeline(raw_path, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Load and prepare data.
    df, X, vectorizer = load_and_prepare(raw_path)

    # 2. Create annotation template if it does not exist.
    create_annotation_template(df, output_dir)

    # 3. Reduce dimensions.
    X_reduced, svd = reduce_dimensions(X)

    predictions = {}
    timings = {}

    # 4. K-Means.
    print("\n3. Running K-Means...")

    start = time.perf_counter()

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=20,
    )

    predictions["kmeans"] = kmeans.fit_predict(X_reduced)

    timings["kmeans"] = time.perf_counter() - start

    # 5. K-Medoids.
    print("4. Running K-Medoids...")

    start = time.perf_counter()

    predictions["kmedoids"], medoids = k_medoids(
        X_reduced,
        k=N_CLUSTERS,
    )

    timings["kmedoids"] = time.perf_counter() - start

    # 6. Hierarchical Clustering.
    print("5. Running Hierarchical Clustering...")

    start = time.perf_counter()

    hierarchical = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        metric="cosine",
        linkage="average",
    )

    predictions["hierarchical"] = hierarchical.fit_predict(X_reduced)

    timings["hierarchical"] = time.perf_counter() - start

    # 7. Save cluster assignments.
    for method, labels in predictions.items():
        df[f"cluster_{method}"] = labels

    df.to_csv(
        output_dir / "clustered_comments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 8. Cluster summaries and metrics.
    summary_rows = []
    comparison_rows = []

    for method, labels in predictions.items():
        metrics = calculate_metrics(
            X_reduced,
            labels,
        )

        top_terms = get_top_terms(
            vectorizer,
            X,
            labels,
        )

        counts = pd.Series(labels).value_counts()

        comparison_rows.append(
            {
                "method": method,
                "number_of_clusters": len(np.unique(labels)),
                "silhouette": metrics["silhouette"],
                "davies_bouldin": metrics["davies_bouldin"],
                "calinski_harabasz": metrics["calinski_harabasz"],
                "runtime_seconds": timings[method],
            }
        )

        for cluster in sorted(np.unique(labels)):
            count = int(counts[cluster])

            summary_rows.append(
                {
                    "method": method,
                    "cluster": int(cluster),
                    "count": count,
                    "percentage": count / len(df) * 100,
                    "dominant_terms": ", ".join(top_terms[int(cluster)]),
                    **metrics,
                    "runtime_seconds": timings[method],
                }
            )

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "cluster_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(comparison_rows).to_csv(
        output_dir / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 9. PCA-style 2D visualization coordinates.
    # SVD is appropriate for sparse TF-IDF; these are its first two
    # components, not conventional PCA components.
    coordinates = X_reduced[:, :2]

    pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "kmeans_cluster": predictions["kmeans"],
            "kmedoids_cluster": predictions["kmedoids"],
            "hierarchical_cluster": predictions["hierarchical"],
            "source": df["source"],
            "language": df["language"],
        }
    ).to_csv(
        output_dir / "pca_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 10. Evaluate manually reviewed labels, if available.
    evaluate_manual_labels(
        df,
        predictions,
        timings,
        output_dir,
    )

    # 11. Save dataset statistics.
    df["source"].value_counts().rename_axis("source").reset_index(
        name="comments"
    ).to_csv(
        output_dir / "source_distribution.csv",
        index=False,
    )

    df["language"].value_counts().rename_axis("language").reset_index(
        name="comments"
    ).to_csv(
        output_dir / "language_distribution.csv",
        index=False,
    )

    print("\n========== PIPELINE COMPLETED ==========")
    print("Raw file:", raw_path)
    print("Processed comments:", len(df))
    print("TF-IDF features:", X.shape[1])
    print("Output folder:", output_dir)

    print("\nModel comparison:")
    print(pd.DataFrame(comparison_rows).to_string(index=False))

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]

    raw_path = project_root / "data" / "raw" / "all_youtube_comments.csv"

    output_dir = project_root / "data" / "processed"

    run_pipeline(
        raw_path,
        output_dir,
    )
