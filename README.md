# Machine Learning Projects

Four educational notebooks by Satyam Kumar Singh, with repeatable preprocessing and evaluation. The table distinguishes real benchmark results from code paths that can currently only be smoke-tested.

| Project | Method | Data and evidence |
|---|---|---|
| [Wine clustering](02-wine-clustering/wine_clustering.ipynb) | Standard scaling, K-means vs. Ward, silhouette, PCA | [UCI Wine, bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html), 178 observations |
| [Breast cancer dataset classification](04-breast-cancer-classification/breast_cancer_classification.ipynb) | Two-hidden-layer neural network vs. logistic regression | [Wisconsin Diagnostic Breast Cancer, bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), 569 observations |
| [News-label classification](03-fake-news-classification/fake_news_classification.ipynb) | Deduplication, TF-IDF and logistic regression vs. majority baseline | Original article CSV not included; synthetic smoke tests only |
| [Historical gender-label exercise](01-gender-classification/gender_classification.ipynb) | Train-only encoding and held-out per-class evaluation | Original CSV and provenance not included; synthetic smoke tests only |

## Reproduce locally

Use Python 3.13 from a clone of this repository. PowerShell instructions:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_notebooks.py
```

For interactive editing, open a notebook **within the cloned repository** in Jupyter and choose the Python interpreter with the installed requirements. For a separate hosted notebook runtime, clone this repository into that runtime and make the checkout the working directory before running the notebook. Do not upload private datasets.

For the two dataset-dependent notebooks, supply the exact CSV after confirming that you have permission to use it:

- `ML_GENDER_CSV`: path to the original `Transformed Data Set - Sheet1.csv`, with a `Gender` target. The experiment recognizes only documented `F` and `M` values; unknown or missing labels are audited and excluded, not reassigned.
- `ML_NEWS_CSV`: path to `news_dataset.csv` with `text` and `label`. Label meaning depends on the source dataset and is not guessed. Normalized duplicate articles of the same label are collapsed; conflicts are excluded before splitting.

The smoke-test command uses deliberately fictional inputs for those two workflows, does not need external dataset access, and does not modify notebook sources. Synthetic metrics are not evidence of real-world performance.

## Evaluation workflow

```mermaid
flowchart LR
    A["Document dataset and audit records"] --> B{"Learning task"}
    B -->|Supervised| C["Deduplicate or validate labels, then stratify train/test"]
    C --> D["Fit preprocessing and model on training only"]
    D --> E["Evaluate once on holdout and compare baseline"]
    B -->|Clustering| F["Scale features and compare K-means and Ward"]
    F --> G["Report silhouette and show PCA projection"]
```

## Verified benchmark results

Measured on Windows with Python 3.13.11, scikit-learn 1.6.1 and SciPy 1.18.1. Six automated tests and all four notebook executions passed. Gender and news notebook runs used only fictional fixtures.

**Wine:** among 18 configurations on 178 observations, K-means at k=3 scored **0.2849** silhouette and Ward at k=3 scored **0.2774**. These are scores in the standardized feature space, not the two-dimensional plot.

![Measured silhouette and PCA comparison for the Wine benchmark](docs/wine-cluster-validation.png)

**Breast cancer:** 455 training rows, 114 stratified test rows, seed 42. The simpler baseline outperformed the neural network on this split.

| Model | Accuracy | Balanced accuracy | Macro F1 | Test errors |
|---|---:|---:|---:|---:|
| Logistic regression | 98.25% | 98.12% | 0.9812 | 2 of 114 |
| Two-hidden-layer MLP | 95.61% | 96.03% | 0.9535 | 5 of 114 |

The MLP emitted a SciPy optimizer compatibility warning (ignored legacy `iprint` option) but completed training. These figures describe one educational benchmark split, not clinical performance. To regenerate the Wine plot from a fresh notebook run: `python verify_notebooks.py --wine-plot docs/wine-cluster-validation.png`.

## Limitations and responsible use

- **Gender labels:** Historical binary codes do not describe gender identity. Do not use this notebook to infer anyone's gender or to make decisions about people. Per-class results do not establish subgroup fairness, and a group split is needed if people occur in multiple rows.
- **News labels:** This is not a fact-checker. Near duplicates, publisher cues, topic shortcuts, and temporal drift can inflate random-split results. A grouped or chronological assessment needs verified metadata.
- **Wine:** Silhouette is an internal separation index. We select on the same unlabeled data and do not infer cultivar identity, causal patterns, or generalization to other wineries.
- **Breast cancer:** This is an educational tabular benchmark, **not a clinical diagnostic system**. The single split does not establish clinical utility or generalizability. Logistic regression is a deliberately simpler comparison. Both models use the same test set.

See [LICENSE](LICENSE). Existing project history and attribution are retained.
