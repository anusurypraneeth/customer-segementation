# Customer Segmentation using K-Means Clustering

Mini machine learning project that segments 200 mall customers into actionable
groups based on Age, Annual Income, and Spending Score, then translates each
segment into a targeted marketing strategy.

## Project structure

```
customer-segmentation/
├── Mall_Customers.csv           # dataset (200 customers)
├── customer_segmentation.py     # full pipeline as a runnable script
├── customer_segmentation.ipynb  # same pipeline as an executed notebook
├── REPORT.md                    # written summary: profiles, strategies, evaluation
├── requirements.txt
└── figures/                     # all generated plots (9 PNGs)
```

## Setup

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python customer_segmentation.py
```

or open `customer_segmentation.ipynb` in Jupyter. Either path regenerates every
figure in `figures/` and rewrites `REPORT.md`. All random components use
`random_state=42`, so results are fully reproducible.

## Method

1. Data understanding and cleaning (drop CustomerID, check missing values and duplicates).
2. EDA: distributions, income vs spending and age vs spending scatter plots, correlation matrix.
3. StandardScaler on Age, AnnualIncome, SpendingScore.
4. K selection with the elbow method (K = 1 to 10) and silhouette scores (K = 2 to 10).
5. Final K-Means (k-means++, n_init=10), PCA projection to 2D with centroids marked.
6. Cluster profiling, tercile-based segment naming, and per-segment marketing strategies.

## Results (from the committed run)

Optimal K = 6, selected by the highest silhouette score (0.4284), consistent
with the flattening of the elbow curve. The six segments:

| Cluster | Segment | Customers | Avg Age | Avg Income (k$) | Avg Spending |
| --- | --- | --- | --- | --- | --- |
| 0 | Older Average Customers | 45 | 56.3 | 54.3 | 49.1 |
| 1 | Young Average Customers | 39 | 26.8 | 57.1 | 48.1 |
| 2 | High Income Low Spenders | 33 | 41.9 | 88.9 | 17.0 |
| 3 | High Income High Spenders | 39 | 32.7 | 86.5 | 82.1 |
| 4 | Low Income High Spenders | 23 | 25.0 | 25.3 | 77.6 |
| 5 | Low Income Low Spenders | 21 | 45.5 | 26.3 | 19.4 |

See `REPORT.md` for the full model selection table, segment strategies,
evaluation, and limitations.

## Dataset

Mall Customer Segmentation Data (Gender, Age, Annual Income in k$, Spending
Score 1-100). Originally published on Kaggle; a public GitHub mirror of the
same file is bundled here as `Mall_Customers.csv`.
