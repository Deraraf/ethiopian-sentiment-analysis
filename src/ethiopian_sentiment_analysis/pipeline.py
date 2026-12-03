from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SYMBOL_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
AMHARIC_RE = re.compile(r"[\u1200-\u137F]")


def identify_language(text: str) -> str:
    text = str(text)
    if AMHARIC_RE.search(text):
        return "Amharic"
    if re.search(r"[\u1360-\u1368]", text):
        return "Amharic"
    if re.search(
        r"\b(good|bad|thank|love|support|problem|news)\b", text, re.IGNORECASE
    ):
        return "English"
    return "Afaan Oromo/Other"


def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = SYMBOL_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates(subset=["comment_id"]).copy()
    cleaned = cleaned.drop_duplicates(subset=["comment_text"])
    cleaned = cleaned[cleaned["comment_text"].astype(str).str.strip().ne("")]
    return cleaned.reset_index(drop=True)


def load_and_prepare(raw_path: Path) -> tuple[pd.DataFrame, sparse.csr_matrix]:
    df = pd.read_csv(raw_path)
    df = remove_duplicates(df)
    df["language"] = df["comment_text"].map(identify_language)
    df["clean_text"] = df["comment_text"].map(normalize_text)
    df = df[df["clean_text"].str.len() >= 3].reset_index(drop=True)

    stop_words = sorted(
        set(ENGLISH_STOP_WORDS) | {"ethiopia", "ethiopian", "ebc", "fana"}
    )
    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    matrix = sparse.csr_matrix(vectorizer.fit_transform(df["clean_text"]))
    nonzero_rows = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    df = df.loc[nonzero_rows].reset_index(drop=True)
    matrix = matrix[nonzero_rows]
    return df, matrix


def k_medoids(
    X: sparse.csr_matrix, k: int = 3, max_iter: int = 100, random_state: int = 42
):
    X = sparse.csr_matrix(X)
    n_rows = int(X.indptr.size) - 1
    if k < 1:
        raise ValueError("k must be at least 1")
    if n_rows < k:
        raise ValueError("k cannot exceed the number of comments")

    rng = np.random.default_rng(random_state)
    n_samples = n_rows
    medoid_indices = rng.choice(n_samples, size=k, replace=False)

    normalized_x = normalize(X, norm="l2", copy=True)
    similarities = (normalized_x @ normalized_x.T).toarray()
    similarities = np.clip(similarities, -1.0, 1.0)
    distances = 1.0 - similarities

    for _ in range(max_iter):
        labels = np.argmin(distances[:, medoid_indices], axis=1)
        new_medoid_indices = medoid_indices.copy()
        for cluster in range(k):
            members = np.flatnonzero(labels == cluster)
            if len(members) == 0:
                continue
            intra = distances[np.ix_(members, members)].sum(axis=1)
            new_medoid_indices[cluster] = members[np.argmin(intra)]
        if np.array_equal(new_medoid_indices, medoid_indices):
            break
        medoid_indices = new_medoid_indices

    labels = np.argmin(distances[:, medoid_indices], axis=1)
    return labels, medoid_indices


def cluster_metrics(X: sparse.csr_matrix, labels: np.ndarray) -> dict:
    dense = X.toarray()
    return {
        "silhouette": silhouette_score(dense, labels),
        "davies_bouldin": davies_bouldin_score(dense, labels),
        "calinski_harabasz": calinski_harabasz_score(dense, labels),
    }


def top_terms(
    vectorizer: TfidfVectorizer,
    X: sparse.csr_matrix,
    labels: np.ndarray,
    n_terms: int = 15,
):
    terms = np.array(vectorizer.get_feature_names_out())
    result = {}
    for cluster in sorted(np.unique(labels)):
        mean_tfidf = np.asarray(X[labels == cluster].mean(axis=0)).ravel()
        result[int(cluster)] = terms[np.argsort(mean_tfidf)[::-1][:n_terms]].tolist()
    return result


def run_pipeline(raw_path: Path, output_dir: Path) -> pd.DataFrame:
    df, X = load_and_prepare(raw_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    sample_size = min(300, len(df))
    sample_indices = rng.choice(len(df), size=sample_size, replace=False)
    annotations = df.iloc[sample_indices][
        [
            "comment_id",
            "comment_text",
            "source",
            "date",
            "platform",
            "post_id",
            "language",
        ]
    ].copy()
    annotations["manual_label"] = ""
    annotation_path = output_dir / "manual_annotations_template.csv"
    annotations.to_csv(annotation_path, index=False)

    timings = {}
    predictions = {}

    start = time.perf_counter()
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    predictions["kmeans"] = kmeans.fit_predict(X)
    timings["kmeans"] = time.perf_counter() - start

    start = time.perf_counter()
    predictions["kmedoids"], _medoid_indices = k_medoids(X, k=3, random_state=42)
    timings["kmedoids"] = time.perf_counter() - start

    start = time.perf_counter()
    hierarchical = AgglomerativeClustering(
        n_clusters=3, metric="cosine", linkage="average"
    )
    predictions["hierarchical"] = hierarchical.fit_predict(X.toarray())
    timings["hierarchical"] = time.perf_counter() - start

    vectorizer = TfidfVectorizer(
        stop_words=sorted(
            set(ENGLISH_STOP_WORDS) | {"ethiopia", "ethiopian", "ebc", "fana"}
        ),
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    vectorizer.fit(df["clean_text"])

    rows = []
    for method, labels in predictions.items():
        df[f"cluster_{method}"] = labels
        metrics = cluster_metrics(X, labels)
        terms = top_terms(vectorizer, X, labels)
        counts = pd.Series(labels).value_counts().sort_index()
        for cluster in sorted(np.unique(labels)):
            rows.append(
                {
                    "method": method,
                    "cluster": int(cluster),
                    "count": int(counts[cluster]),
                    "percentage": float(counts[cluster] / len(df) * 100),
                    "dominant_terms": ", ".join(terms[int(cluster)]),
                    **metrics,
                    "runtime_seconds": timings[method],
                }
            )

    cluster_summary = pd.DataFrame(rows)
    cluster_summary.to_csv(output_dir / "cluster_summary.csv", index=False)

    ground_truth_path = output_dir / "manual_annotations.csv"
    if ground_truth_path.exists():
        ground_truth = pd.read_csv(ground_truth_path)
        if "comment_id" in ground_truth and "manual_label" in ground_truth:
            merged = df.merge(
                ground_truth[["comment_id", "manual_label"]],
                on="comment_id",
                how="inner",
            )
            valid = merged["manual_label"].isin(["positive", "negative", "neutral"])
            truth = merged.loc[valid, "manual_label"].astype("category")
            truth_codes = truth.cat.codes
            if not len(truth_codes):
                raise ValueError("manual_annotations.csv has no valid sentiment labels")
            evaluation_rows = []
            for method in predictions:
                predicted = merged.loc[valid, f"cluster_{method}"].to_numpy()
                evaluation_rows.append(
                    {
                        "method": method,
                        "ari": adjusted_rand_score(truth_codes, predicted),
                        "nmi": normalized_mutual_info_score(truth_codes, predicted),
                        "runtime_seconds": timings[method],
                        "annotated_count": int(valid.sum()),
                    }
                )
            pd.DataFrame(evaluation_rows).to_csv(
                output_dir / "external_evaluation.csv", index=False
            )

    df.to_csv(output_dir / "clustered_comments.csv", index=False)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(X.toarray())
    pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "kmeans_cluster": predictions["kmeans"],
            "kmedoids_cluster": predictions["kmedoids"],
            "hierarchical_cluster": predictions["hierarchical"],
            "source": df.get("source", pd.Series("Unknown", index=df.index)),
            "language": df["language"],
        }
    ).to_csv(output_dir / "pca_coordinates.csv", index=False)

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    run_pipeline(
        project_root / "data" / "raw" / "all_youtube_comments.csv",
        project_root / "data" / "processed",
    )
