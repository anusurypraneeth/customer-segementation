# %% [markdown]
# # Customer Segmentation using K-Means Clustering
#
# End-to-end mini project: data understanding, cleaning, EDA, preprocessing,
# model selection (elbow method + silhouette analysis), K-Means training,
# PCA-based cluster visualization, cluster profiling, and business insights.
#
# Dataset: Mall Customer Segmentation (200 customers).
#
# Outputs: all plots are saved to `figures/` and the written summary to `REPORT.md`.
#
# Run as a script: `python customer_segmentation.py`

# %% [markdown]
# ## Phase 1: Setup

# %%
from collections import Counter
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

# Detect execution context. Use the inline backend in notebooks and the
# non-interactive Agg backend when running as a plain script.
IN_NOTEBOOK = True
try:
    get_ipython().run_line_magic("matplotlib", "inline")  # type: ignore[name-defined]
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

if IN_NOTEBOOK:
    from IPython.display import display

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = Path("Mall_Customers.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (7, 4.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def show(obj):
    """Pretty display in notebooks, plain print in scripts."""
    if IN_NOTEBOOK:
        display(obj)
    else:
        print(obj)
        print()


def save_fig(fig, filename):
    """Save a figure to figures/ and show it inline when running in a notebook."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)
    print(f"Saved figures/{filename}")


# %% [markdown]
# ## Phase 2: Data Understanding

# %%
df = pd.read_csv(DATA_PATH)

print("First five rows:")
show(df.head())

print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print()

print("Data types:")
show(df.dtypes)

print("Missing values per column:")
show(df.isnull().sum())

print(f"Duplicate rows: {df.duplicated().sum()}")
print()

print("Descriptive statistics:")
show(df.describe())

# %% [markdown]
# ## Phase 3: Data Cleaning

# %%
# Standardize column names and drop the identifier column, which carries no
# behavioral information and would only add noise to distance calculations.
df = df.rename(columns={
    "Genre": "Gender",
    "Annual Income (k$)": "AnnualIncome",
    "Spending Score (1-100)": "SpendingScore",
})
df = df.drop(columns=["CustomerID"])

# Handle missing values and duplicates. None are expected in this dataset,
# but the steps are included so the pipeline is robust to other inputs.
n_missing = int(df.isnull().sum().sum())
if n_missing:
    df = df.dropna()

n_dupes = int(df.duplicated().sum())
if n_dupes:
    df = df.drop_duplicates()

print(f"Missing values removed: {n_missing}")
print(f"Duplicate rows removed: {n_dupes}")
print(f"Clean dataset shape: {df.shape}")
show(df.head())

# %% [markdown]
# ## Phase 4: Exploratory Data Analysis

# %%
# Distributions of the three numerical features.
dist_specs = [
    ("Age", "Age (years)", "age_distribution.png", "#4C72B0"),
    ("AnnualIncome", "Annual income (k$)", "income_distribution.png", "#55A868"),
    ("SpendingScore", "Spending score (1-100)", "spending_distribution.png", "#C44E52"),
]
for col, label, fname, color in dist_specs:
    fig, ax = plt.subplots()
    ax.hist(df[col], bins=15, color=color, edgecolor="white")
    ax.set_xlabel(label)
    ax.set_ylabel("Number of customers")
    ax.set_title(f"Distribution of {label.lower()}")
    save_fig(fig, fname)

# %%
# Income vs spending score. Visually separable groups here are the first
# indication that the data has natural cluster structure.
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df["AnnualIncome"], df["SpendingScore"], s=35, alpha=0.75,
           color="#4C72B0", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Annual income (k$)")
ax.set_ylabel("Spending score (1-100)")
ax.set_title("Annual income vs spending score")
save_fig(fig, "income_vs_spending.png")

# %%
# Age vs spending score. High spending scores concentrate among younger customers.
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df["Age"], df["SpendingScore"], s=35, alpha=0.75,
           color="#55A868", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Age (years)")
ax.set_ylabel("Spending score (1-100)")
ax.set_title("Age vs spending score")
save_fig(fig, "age_vs_spending.png")

# %%
# Correlation matrix of the numerical features.
num_cols = ["Age", "AnnualIncome", "SpendingScore"]
corr = df[num_cols].corr()
print("Correlation matrix:")
show(corr.round(3))

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(num_cols)))
ax.set_xticklabels(num_cols, rotation=30, ha="right")
ax.set_yticks(range(len(num_cols)))
ax.set_yticklabels(num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.6 else "black")
ax.set_title("Correlation matrix")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.85)
save_fig(fig, "correlation_matrix.png")

# %% [markdown]
# ## Phase 5: Feature Selection and Preprocessing

# %%
# Cluster on Age, Annual Income, and Spending Score. Scaling is essential for
# K-Means: without it, income (range 15-137) would dominate the Euclidean
# distance over spending score and age.
features = ["Age", "AnnualIncome", "SpendingScore"]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Feature means after scaling (should be ~0):", np.round(X_scaled.mean(axis=0), 3))
print("Feature std devs after scaling (should be ~1):", np.round(X_scaled.std(axis=0), 3))

# %% [markdown]
# ## Phase 6: Choosing the Number of Clusters

# %%
k_values = range(1, 11)
inertias = []
silhouettes = {}

for k in k_values:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels_k = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    if k >= 2:
        silhouettes[k] = silhouette_score(X_scaled, labels_k)

selection = pd.DataFrame({
    "K": list(k_values),
    "Inertia": np.round(inertias, 1),
    "Silhouette": [np.nan] + [round(silhouettes[k], 4) for k in range(2, 11)],
})
print("Model selection results:")
show(selection)

best_k = max(silhouettes, key=silhouettes.get)
print(f"Chosen K = {best_k} (highest silhouette score = {silhouettes[best_k]:.4f}, "
      f"consistent with the flattening of the elbow curve)")

# %%
fig, ax = plt.subplots()
ax.plot(list(k_values), inertias, marker="o", color="#4C72B0")
ax.axvline(best_k, color="#C44E52", linestyle="--", linewidth=1.2,
           label=f"Chosen K = {best_k}")
ax.set_xlabel("Number of clusters (K)")
ax.set_ylabel("Inertia (within-cluster sum of squares)")
ax.set_title("Elbow curve")
ax.set_xticks(list(k_values))
ax.legend()
save_fig(fig, "elbow_curve.png")

# %%
fig, ax = plt.subplots()
ks = sorted(silhouettes)
ax.plot(ks, [silhouettes[k] for k in ks], marker="o", color="#55A868")
ax.axvline(best_k, color="#C44E52", linestyle="--", linewidth=1.2,
           label=f"Chosen K = {best_k}")
ax.set_xlabel("Number of clusters (K)")
ax.set_ylabel("Average silhouette score")
ax.set_title("Silhouette scores by K")
ax.set_xticks(ks)
ax.legend()
save_fig(fig, "silhouette_scores.png")

# %% [markdown]
# ## Phase 7: Model Building

# %%
kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("Cluster labels added to the dataset:")
show(df.head())
print("Customers per cluster:")
show(df["Cluster"].value_counts().sort_index())

# %% [markdown]
# ## Phase 8: Cluster Visualization (PCA)

# %%
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
centroids_pca = pca.transform(kmeans.cluster_centers_)
evr = pca.explained_variance_ratio_
print(f"Variance explained by 2 components: {evr.sum():.1%} "
      f"(PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%})")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
cmap = plt.get_cmap("tab10")
for c in range(best_k):
    mask = (df["Cluster"] == c).to_numpy()
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=38, alpha=0.85,
               color=cmap(c), edgecolor="white", linewidth=0.4,
               label=f"Cluster {c}")
ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1], marker="X", s=220,
           color="black", edgecolor="white", linewidth=1.2,
           label="Centroids", zorder=5)
ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)")
ax.set_ylabel(f"PC2 ({evr[1]:.0%} of variance)")
ax.set_title(f"Customer segments (K = {best_k}), PCA projection")
ax.legend(loc="best", frameon=True)
save_fig(fig, "clusters_pca.png")

# %% [markdown]
# ## Phase 9: Cluster Analysis

# %%
profile = df.groupby("Cluster").agg(
    Customers=("Cluster", "size"),
    AvgAge=("Age", "mean"),
    AvgIncome=("AnnualIncome", "mean"),
    AvgSpending=("SpendingScore", "mean"),
).round(1)

if "Gender" in df.columns:
    profile["FemalePct"] = (
        df.groupby("Cluster")["Gender"]
        .apply(lambda s: (s == "Female").mean() * 100)
        .round(1)
    )

print("Cluster profiles (averages per cluster):")
show(profile)

# %%
# Assign meaningful names by comparing each cluster's averages with the
# overall income and spending terciles (Low / Average / High). Age is used
# as a qualifier when two clusters share the same archetype.
inc_lo, inc_hi = df["AnnualIncome"].quantile([1 / 3, 2 / 3])
sp_lo, sp_hi = df["SpendingScore"].quantile([1 / 3, 2 / 3])
age_med = df["Age"].median()
print(f"Income terciles: {inc_lo:.1f} / {inc_hi:.1f} k$ | "
      f"Spending terciles: {sp_lo:.1f} / {sp_hi:.1f} | Median age: {age_med}")


def tier(value, low_cut, high_cut):
    if value < low_cut:
        return "Low"
    if value >= high_cut:
        return "High"
    return "Average"


tiers = {}
for c, row in profile.iterrows():
    tiers[c] = {
        "income": tier(row["AvgIncome"], inc_lo, inc_hi),
        "spending": tier(row["AvgSpending"], sp_lo, sp_hi),
        "age": "Young" if row["AvgAge"] < age_med else "Older",
    }


def base_name(t):
    if t["income"] == "Average" and t["spending"] == "Average":
        return "Average Customers"
    return f"{t['income']} Income {t['spending']} Spenders"


base_names = {c: base_name(t) for c, t in tiers.items()}
name_counts = Counter(base_names.values())
cluster_names = {}
for c, n in base_names.items():
    cluster_names[c] = f"{tiers[c]['age']} {n}" if name_counts[n] > 1 else n

# Guarantee uniqueness in the unlikely case two clusters still share a name.
final_counts = Counter(cluster_names.values())
seen = Counter()
for c in sorted(cluster_names):
    n = cluster_names[c]
    if final_counts[n] > 1:
        seen[n] += 1
        cluster_names[c] = f"{n} ({seen[n]})"

profile["Segment"] = pd.Series(cluster_names)
print("Named segments:")
show(profile[["Segment", "Customers", "AvgAge", "AvgIncome", "AvgSpending"]])

# %% [markdown]
# ## Phase 10: Business Insights

# %%
def segment_strategy(t):
    inc, sp = t["income"], t["spending"]
    if inc == "High" and sp == "High":
        return ("Priority retention segment with the highest revenue potential. "
                "Offer premium products, a VIP loyalty tier, early access to new "
                "launches, and personalized service. Protect this group from "
                "churn with proactive engagement rather than discounts.")
    if inc == "High" and sp == "Low":
        return ("Largest untapped opportunity: these customers can afford to "
                "spend more but currently do not. Use personalized "
                "recommendations, quality and exclusivity messaging, and "
                "selective time-limited offers to convert purchasing capacity "
                "into actual purchases.")
    if inc == "Low" and sp == "High":
        return ("Highly engaged but budget constrained. Keep them active with "
                "discounts, cashback, bundle deals, and installment payment "
                "options, while monitoring promotion depth so margins stay "
                "protected.")
    if inc == "Low" and sp == "Low":
        return ("Lowest priority for paid acquisition spend. Serve through "
                "low-cost channels, entry-level products, and seasonal "
                "clearance sales. Avoid expensive targeted campaigns for this "
                "group.")
    return ("Solid mid-market segment near the overall average. Maintain "
            "steady engagement with a loyalty program, personalized cross-sell "
            "and upsell recommendations, and seasonal offers designed to move "
            "them toward the high-value segments over time.")


CHANNEL = {
    "Young": ("Reach them primarily through social media, influencer "
              "partnerships, and mobile-first experiences."),
    "Older": ("Reach them primarily through email, in-store service, and "
              "traditional media."),
}

strategies = {}
for c in sorted(cluster_names):
    t = tiers[c]
    strategies[c] = f"{segment_strategy(t)} {CHANNEL[t['age']]}"

for c in sorted(strategies):
    n_cust = int(profile.loc[c, "Customers"])
    print(f"Cluster {c} - {cluster_names[c]} ({n_cust} customers)")
    print(strategies[c])
    print()

# %% [markdown]
# ## Phase 11: Model Evaluation

# %%
final_silhouette = silhouette_score(X_scaled, df["Cluster"])
print(f"Final silhouette score (K = {best_k}): {final_silhouette:.4f}")

justification = (
    f"K = {best_k} produces the highest silhouette score ({final_silhouette:.4f}) "
    f"across K = 2 to 10, and the elbow curve flattens in the same region. "
    f"Larger K adds little compactness while producing segments too small "
    f"and too similar to act on commercially."
)
print(justification)
print()

LIMITATIONS = [
    "K-Means assumes roughly spherical, similarly sized clusters; real "
    "customer segments can have irregular shapes and densities.",
    "The number of clusters must be specified in advance; the elbow and "
    "silhouette methods guide the choice but do not guarantee the "
    "business-optimal K.",
    "Results are sensitive to centroid initialization; mitigated here with "
    "k-means++ initialization, n_init=10 restarts, and a fixed random_state "
    "for reproducibility.",
    "Centroids are means, so K-Means is sensitive to outliers.",
    "Only three demographic and score features are used; behavioral data "
    "(purchase history, frequency, channel) would produce richer segments.",
    "Clusters describe current behavior, not causes, and can drift over "
    "time, so the segmentation should be refreshed periodically.",
]
print("Limitations of K-Means for this problem:")
for item in LIMITATIONS:
    print("-", item)

# %% [markdown]
# ## Report Generation

# %%
def md_table(frame, index_label=None):
    """Render a DataFrame as a Markdown table without external dependencies."""
    cols = list(frame.columns)
    n_cols = len(cols) + (1 if index_label else 0)
    header_cells = ([index_label] if index_label else []) + cols
    lines = [
        "| " + " | ".join(str(c) for c in header_cells) + " |",
        "| " + " | ".join(["---"] * n_cols) + " |",
    ]
    for idx, row in frame.iterrows():
        vals = [("-" if pd.isna(v) else str(v)) for v in row.values]
        if index_label:
            vals = [str(idx)] + vals
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


corr_as = corr.loc["Age", "SpendingScore"]
corr_ai = corr.loc["Age", "AnnualIncome"]
corr_is = corr.loc["AnnualIncome", "SpendingScore"]

report = []
report.append("# Customer Segmentation Report: K-Means Clustering")
report.append("")
report.append("## 1. Objective")
report.append(
    "Segment mall customers into distinct groups based on age, annual income, "
    "and spending score, and translate the segments into targeted marketing actions."
)
report.append("")
report.append("## 2. Data")
report.append(
    f"The Mall Customer Segmentation dataset contains {len(df)} customers with "
    f"gender, age, annual income (k$), and spending score (1-100). The data had "
    f"{n_missing} missing values and {n_dupes} duplicate rows. CustomerID was "
    f"dropped as a non-informative identifier."
)
report.append("")
report.append("## 3. Exploratory Findings")
report.append(
    f"Correlations between the features are weak to moderate: age vs spending "
    f"score r = {corr_as:.2f}, age vs income r = {corr_ai:.2f}, income vs "
    f"spending score r = {corr_is:.2f}. The three features therefore contribute "
    f"largely independent information. The income vs spending scatter plot shows "
    f"visually separable customer groups, indicating natural cluster structure. "
    f"High spending scores concentrate among younger customers."
)
report.append("")
report.append("## 4. Method")
report.append(
    "Features used: Age, AnnualIncome, SpendingScore, standardized with "
    "StandardScaler so no single feature dominates the Euclidean distance. "
    "K-Means was run with k-means++ initialization, n_init=10, and "
    f"random_state={RANDOM_STATE} for reproducibility. K was evaluated from 1 "
    "to 10 with the elbow method (inertia) and from 2 to 10 with the average "
    "silhouette score."
)
report.append("")
report.append("## 5. Model Selection")
report.append(md_table(selection.set_index("K"), index_label="K"))
report.append("")
report.append(
    f"Chosen K = {best_k}: highest silhouette score ({silhouettes[best_k]:.4f}), "
    f"consistent with the flattening of the elbow curve in the same region."
)
report.append("")
report.append("## 6. Segment Profiles")
profile_cols = ["Segment", "Customers", "AvgAge", "AvgIncome", "AvgSpending"]
if "FemalePct" in profile.columns:
    profile_cols.append("FemalePct")
report.append(md_table(profile[profile_cols], index_label="Cluster"))
report.append("")
report.append(
    f"Naming thresholds (overall terciles): income {inc_lo:.1f} / {inc_hi:.1f} "
    f"k$ and spending score {sp_lo:.1f} / {sp_hi:.1f} define Low, Average, and "
    f"High tiers; the median age of {age_med} separates Young from Older. PCA "
    f"projection of the clusters is in figures/clusters_pca.png (2 components "
    f"explain {evr.sum():.0%} of the variance)."
)
report.append("")
report.append("## 7. Marketing Strategy per Segment")
for c in sorted(cluster_names):
    r = profile.loc[c]
    share = r["Customers"] / len(df) * 100
    report.append(f"### Cluster {c}: {cluster_names[c]}")
    report.append(
        f"Profile: {int(r['Customers'])} customers ({share:.0f}% of the base), "
        f"average age {r['AvgAge']}, average income {r['AvgIncome']} k$, "
        f"average spending score {r['AvgSpending']}."
    )
    report.append("")
    report.append(strategies[c])
    report.append("")
report.append("## 8. How to Use These Segments")
report.append(
    "Segment membership supports targeted campaigns in three ways. First, "
    "budget allocation: concentrate acquisition and retention spend on the "
    "segments with the highest revenue potential instead of broadcasting to "
    "all customers. Second, message and offer design: each segment receives "
    "creative, offers, and channels matched to its profile, which typically "
    "raises conversion rates and lowers cost per acquisition compared with "
    "untargeted campaigns. Third, measurement: track average order value, "
    "repeat purchase rate, and campaign ROI per segment, and re-run the "
    "clustering periodically as customer behavior shifts."
)
report.append("")
report.append("## 9. Evaluation")
report.append(
    f"Final silhouette score at K = {best_k}: {final_silhouette:.4f}. Scores "
    f"in the 0.4 to 0.5 range indicate moderate but clearly present cluster "
    f"structure, which is typical for demographic and behavioral score data. "
    f"{justification}"
)
report.append("")
report.append("## 10. Limitations")
for item in LIMITATIONS:
    report.append(f"- {item}")
report.append("")
report.append("## 11. Reproducibility")
report.append(
    f"All random components use random_state={RANDOM_STATE}. Re-running "
    "`python customer_segmentation.py` regenerates every figure in `figures/` "
    "and this report."
)
report.append("")

Path("REPORT.md").write_text("\n".join(report), encoding="utf-8")
print("Wrote REPORT.md")

# %% [markdown]
# ## Run Summary

# %%
print("Project complete.")
print(f"Optimal K: {best_k}")
print(f"Final silhouette score: {final_silhouette:.4f}")
print("Segments:")
for c in sorted(cluster_names):
    r = profile.loc[c]
    print(f"  Cluster {c}: {cluster_names[c]} | n={int(r['Customers'])}, "
          f"avg age {r['AvgAge']}, avg income {r['AvgIncome']} k$, "
          f"avg spending {r['AvgSpending']}")
print("Figures saved in ./figures, full write-up in REPORT.md")
