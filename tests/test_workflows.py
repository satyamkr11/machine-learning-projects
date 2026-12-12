import numpy as np
import pandas as pd
import pytest

from workflows import audit_news, breast_cancer_experiment, gender_experiment, news_experiment, wine_experiment


def test_unknown_gender_labels_and_feature_duplicates_are_not_assigned():
    rows = [{"age_band": i, "category": "b" if i % 3 else None,
             "Gender": "F" if i % 2 else "M"} for i in range(32)]
    rows += [rows[0], dict(rows[1], Gender="M"), {"age_band": -1, "Gender": "unknown"}]
    audit, score, baseline = gender_experiment(pd.DataFrame(rows))
    assert audit["unknown_or_missing_labels"] == 1
    assert audit["duplicate_rows_removed"] == 1
    assert audit["conflicting_feature_rows_removed"] == 2
    assert score["confusion_matrix"].shape == (2, 2)
    assert baseline["macro_f1"] >= 0


def test_news_duplicate_and_conflict_preflight():
    raw = pd.DataFrame({"text": ["Example one!", "EXAMPLE ONE", "Different", "different!", "  ", None],
                        "label": [0, 0, 1, 0, 0, 1]})
    records, audit = audit_news(raw)
    assert len(records) == 1
    assert audit == {"rows": 6, "missing_or_blank": 2, "conflicting_duplicate_rows": 2,
                     "same_label_duplicate_rows": 1, "unique_articles": 1}


def test_news_evaluation_holds_out_articles():
    raw = pd.DataFrame({"text": [f"synthetic {'apple orchard' if i % 2 else 'rail carriage'} item{i}"
                                 for i in range(30)],
                        "label": [i % 2 for i in range(30)]})
    audit, score, _ = news_experiment(raw)
    assert audit["cross_split_exact_duplicates"] == 0
    assert audit["test_rows"] == 6
    assert score["confusion_matrix"].sum() == 6


def test_wine_clustering_uses_two_methods_and_pca():
    scores, coords, labels, explained = wine_experiment()
    assert set(scores.method) == {"KMeans", "Ward"}
    assert len(scores) == 18
    assert coords.shape == (178, 2)
    assert labels.shape == (178,)
    assert (scores.silhouette.abs() <= 1).all()
    assert 0 < np.sum(explained) < 1


def test_breast_cancer_comparison_uses_held_out_examples():
    train, test, models = breast_cancer_experiment()
    assert (train, test) == (455, 114)
    assert set(models) == {"Logistic regression", "Neural network (MLP)"}
    assert all(m["confusion_matrix"].sum() == test for m in models.values())


def test_missing_data_is_not_silently_imputed_as_labels():
    with pytest.raises(ValueError, match="Gender"):
        gender_experiment(pd.DataFrame({"a": [1]}))
    with pytest.raises(ValueError, match="text and label"):
        audit_news(pd.DataFrame({"text": ["x"]}))
