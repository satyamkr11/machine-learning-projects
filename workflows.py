"""Reproducible educational ML workflows (not production decision tools)."""
from pathlib import Path
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    f1_score, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42


def csv_input(filename, env_key):
    """Support a specific explicit path, current working directory or Colab upload."""
    supplied = os.environ.get(env_key)
    path = Path(supplied or filename)
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"Set {env_key} to the exact CSV path or put {filename} in the working directory. "
        "Consult README.md for accepted schemas and data limitations."
    )


def classification_results(y, predictions):
    labels = sorted(pd.unique(y))
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=labels),
        "labels": labels,
        "per_class": classification_report(y, predictions, labels=labels, zero_division=0),
    }


def report(info):
    print({k: info[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")})
    print("Confusion matrix: rows=true, columns=predicted; labels:", info["labels"])
    print(info["confusion_matrix"])
    print(info["per_class"])


def split_classification(x, y):
    if y.nunique() < 2 or y.value_counts().min() < 5:
        raise ValueError("Need at least five independent records per class.")
    test_size = max(y.nunique(), int(np.ceil(0.2 * len(y))))
    return train_test_split(x, y, test_size=test_size, stratify=y, random_state=SEED)


def gender_experiment(df):
    """Reproduce a historical dataset-label exercise without endorsing inference."""
    if "Gender" not in df:
        raise ValueError("Expected a Gender label column.")
    x = df.drop(columns="Gender").copy()
    suspected = [c for c in x if re.search(
        r"(^|[^a-z])(gender|sex|name|email|id)([^a-z]|$)", c.lower()
    )]
    x = x.drop(columns=suspected).replace(r"^\s*$", np.nan, regex=True)
    x = x.dropna(axis=1, how="all")
    if x.empty:
        raise ValueError("No usable feature columns.")
    # Never map unknown encodings or missing data to a known label.
    enc = df.Gender.astype("string").str.strip().str.upper().map({"F": "F", "M": "M"})
    valid = enc.notna()
    x = x.loc[valid]
    y = enc.loc[valid].astype(str)
    audited = x.assign(_label=y.to_numpy())
    mixed = audited.groupby(list(x.columns), dropna=False, sort=False)["_label"].transform("nunique")
    conflict_rows = int((mixed > 1).sum())
    consistent = audited.loc[(mixed == 1).to_numpy()]
    records = consistent.drop_duplicates()
    data_audit = {
        "rows": len(df), "unknown_or_missing_labels": int((~valid).sum()),
        "conflicting_feature_rows_removed": conflict_rows,
        "duplicate_rows_removed": len(consistent) - len(records),
        "excluded_columns": suspected,
        "missing_values": int(records.drop(columns="_label").isna().sum().sum()),
        "label_counts_after_cleaning": records["_label"].value_counts().to_dict(),
    }
    x = records.drop(columns="_label")
    y = records["_label"]
    x_train, x_test, y_train, y_test = split_classification(x, y)
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                      OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude=np.number)),
    ])
    model = make_pipeline(prep, LogisticRegression(solver="newton-cg", max_iter=2000, random_state=SEED))
    model.fit(x_train, y_train)
    base = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return (data_audit, classification_results(y_test, model.predict(x_test)),
            classification_results(y_test, base.predict(x_test)))


def wine_experiment():
    """Evaluate clustering on standardised UCI Wine features, not cultivar labels."""
    data = load_wine(as_frame=True)
    scaled = StandardScaler().fit_transform(data.data)
    scores = []
    solutions = {}
    # Constrain CPU threads for repeatability and Windows OpenMP/BLAS behaviour.
    with threadpool_limits(limits=1):
        for k in range(2, 11):
            for name, model in (
                ("KMeans", KMeans(n_clusters=k, random_state=SEED, n_init=20)),
                ("Ward", AgglomerativeClustering(n_clusters=k, linkage="ward")),
            ):
                labels = model.fit_predict(scaled)
                solutions[name, k] = labels
                scores.append({"method": name, "k": k, "silhouette": silhouette_score(scaled, labels)})
        pca = PCA(n_components=2, svd_solver="full")
        coords = pca.fit_transform(scaled)
    table = pd.DataFrame(scores).sort_values(["silhouette", "k", "method"], ascending=[False, True, True])
    best = table.iloc[0]
    labels = solutions[best["method"], best["k"]]
    return table, coords, labels, pca.explained_variance_ratio_


def canonical_text(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def audit_news(df):
    if not {"text", "label"}.issubset(df):
        raise ValueError("Expected text and label columns.")
    news = df[["text", "label"]].dropna().copy()
    news["key"] = news["text"].map(canonical_text)
    news = news.loc[news["key"].str.len() > 0]
    conflicts = news.groupby("key")["label"].transform("nunique") > 1
    consistent = news.loc[~conflicts]
    records = consistent.drop_duplicates("key")
    audit = {
        "rows": len(df), "missing_or_blank": len(df) - len(news),
        "conflicting_duplicate_rows": int(conflicts.sum()),
        "same_label_duplicate_rows": len(consistent) - len(records),
        "unique_articles": len(records),
    }
    return records, audit


def news_experiment(df):
    news, audit = audit_news(df)
    train, test, y_train, y_test = split_classification(news, news["label"])
    if not set(train["key"]).isdisjoint(test["key"]):
        raise RuntimeError("Normalized duplicate articles crossed the split.")
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, sublinear_tf=True),
        LogisticRegression(solver="newton-cg", max_iter=1500, random_state=SEED),
    )
    pipe.fit(train["text"], y_train)
    base = DummyClassifier(strategy="most_frequent").fit(train["text"], y_train)
    audit.update({"train_rows": len(train), "test_rows": len(test), "cross_split_exact_duplicates": 0})
    return (audit, classification_results(y_test, pipe.predict(test["text"])),
            classification_results(y_test, base.predict(test["text"])))


def breast_cancer_experiment():
    data = load_breast_cancer(as_frame=True)
    x_train, x_test, y_train, y_test = split_classification(data.data, data.target)
    models = {
        "Logistic regression": LogisticRegression(solver="newton-cg", max_iter=2000, random_state=SEED),
        "Neural network (MLP)": MLPClassifier(
            hidden_layer_sizes=(20, 20), solver="lbfgs", max_iter=500,
            random_state=SEED,
        ),
    }
    results = {}
    for name, model in models.items():
        pipe = make_pipeline(StandardScaler(), model)
        with threadpool_limits(limits=1):
            pipe.fit(x_train, y_train)
            results[name] = classification_results(y_test, pipe.predict(x_test))
    return len(x_train), len(x_test), results
