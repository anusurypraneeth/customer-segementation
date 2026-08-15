# Customer Segmentation Report: K-Means Clustering

## 1. Objective
Segment mall customers into distinct groups based on age, annual income, and spending score, and translate the segments into targeted marketing actions.

## 2. Data
The Mall Customer Segmentation dataset contains 200 customers with gender, age, annual income (k$), and spending score (1-100). The data had 0 missing values and 0 duplicate rows. CustomerID was dropped as a non-informative identifier.

## 3. Exploratory Findings
Correlations between the features are weak to moderate: age vs spending score r = -0.33, age vs income r = -0.01, income vs spending score r = 0.01. The three features therefore contribute largely independent information. The income vs spending scatter plot shows visually separable customer groups, indicating natural cluster structure. High spending scores concentrate among younger customers.

## 4. Method
Features used: Age, AnnualIncome, SpendingScore, standardized with StandardScaler so no single feature dominates the Euclidean distance. K-Means was run with k-means++ initialization, n_init=10, and random_state=42 for reproducibility. K was evaluated from 1 to 10 with the elbow method (inertia) and from 2 to 10 with the average silhouette score.

## 5. Model Selection
| K | Inertia | Silhouette |
| --- | --- | --- |
| 1 | 600.0 | - |
| 2 | 389.4 | 0.3355 |
| 3 | 295.2 | 0.3578 |
| 4 | 205.2 | 0.404 |
| 5 | 168.2 | 0.4166 |
| 6 | 133.9 | 0.4284 |
| 7 | 117.0 | 0.4172 |
| 8 | 103.9 | 0.4082 |
| 9 | 93.1 | 0.4177 |
| 10 | 82.4 | 0.4066 |

Chosen K = 6: highest silhouette score (0.4284), consistent with the flattening of the elbow curve in the same region.

## 6. Segment Profiles
| Cluster | Segment | Customers | AvgAge | AvgIncome | AvgSpending | FemalePct |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Older Average Customers | 45 | 56.3 | 54.3 | 49.1 | 57.8 |
| 1 | Young Average Customers | 39 | 26.8 | 57.1 | 48.1 | 64.1 |
| 2 | High Income Low Spenders | 33 | 41.9 | 88.9 | 17.0 | 42.4 |
| 3 | High Income High Spenders | 39 | 32.7 | 86.5 | 82.1 | 53.8 |
| 4 | Low Income High Spenders | 23 | 25.0 | 25.3 | 77.6 | 56.5 |
| 5 | Low Income Low Spenders | 21 | 45.5 | 26.3 | 19.4 | 61.9 |

Naming thresholds (overall terciles): income 48.0 / 72.0 k$ and spending score 41.3 / 59.0 define Low, Average, and High tiers; the median age of 36.0 separates Young from Older. PCA projection of the clusters is in figures/clusters_pca.png (2 components explain 78% of the variance).

## 7. Marketing Strategy per Segment
### Cluster 0: Older Average Customers
Profile: 45 customers (22% of the base), average age 56.3, average income 54.3 k$, average spending score 49.1.

Solid mid-market segment near the overall average. Maintain steady engagement with a loyalty program, personalized cross-sell and upsell recommendations, and seasonal offers designed to move them toward the high-value segments over time. Reach them primarily through email, in-store service, and traditional media.

### Cluster 1: Young Average Customers
Profile: 39 customers (20% of the base), average age 26.8, average income 57.1 k$, average spending score 48.1.

Solid mid-market segment near the overall average. Maintain steady engagement with a loyalty program, personalized cross-sell and upsell recommendations, and seasonal offers designed to move them toward the high-value segments over time. Reach them primarily through social media, influencer partnerships, and mobile-first experiences.

### Cluster 2: High Income Low Spenders
Profile: 33 customers (16% of the base), average age 41.9, average income 88.9 k$, average spending score 17.0.

Largest untapped opportunity: these customers can afford to spend more but currently do not. Use personalized recommendations, quality and exclusivity messaging, and selective time-limited offers to convert purchasing capacity into actual purchases. Reach them primarily through email, in-store service, and traditional media.

### Cluster 3: High Income High Spenders
Profile: 39 customers (20% of the base), average age 32.7, average income 86.5 k$, average spending score 82.1.

Priority retention segment with the highest revenue potential. Offer premium products, a VIP loyalty tier, early access to new launches, and personalized service. Protect this group from churn with proactive engagement rather than discounts. Reach them primarily through social media, influencer partnerships, and mobile-first experiences.

### Cluster 4: Low Income High Spenders
Profile: 23 customers (12% of the base), average age 25.0, average income 25.3 k$, average spending score 77.6.

Highly engaged but budget constrained. Keep them active with discounts, cashback, bundle deals, and installment payment options, while monitoring promotion depth so margins stay protected. Reach them primarily through social media, influencer partnerships, and mobile-first experiences.

### Cluster 5: Low Income Low Spenders
Profile: 21 customers (10% of the base), average age 45.5, average income 26.3 k$, average spending score 19.4.

Lowest priority for paid acquisition spend. Serve through low-cost channels, entry-level products, and seasonal clearance sales. Avoid expensive targeted campaigns for this group. Reach them primarily through email, in-store service, and traditional media.

## 8. How to Use These Segments
Segment membership supports targeted campaigns in three ways. First, budget allocation: concentrate acquisition and retention spend on the segments with the highest revenue potential instead of broadcasting to all customers. Second, message and offer design: each segment receives creative, offers, and channels matched to its profile, which typically raises conversion rates and lowers cost per acquisition compared with untargeted campaigns. Third, measurement: track average order value, repeat purchase rate, and campaign ROI per segment, and re-run the clustering periodically as customer behavior shifts.

## 9. Evaluation
Final silhouette score at K = 6: 0.4284. Scores in the 0.4 to 0.5 range indicate moderate but clearly present cluster structure, which is typical for demographic and behavioral score data. K = 6 produces the highest silhouette score (0.4284) across K = 2 to 10, and the elbow curve flattens in the same region. Larger K adds little compactness while producing segments too small and too similar to act on commercially.

## 10. Limitations
- K-Means assumes roughly spherical, similarly sized clusters; real customer segments can have irregular shapes and densities.
- The number of clusters must be specified in advance; the elbow and silhouette methods guide the choice but do not guarantee the business-optimal K.
- Results are sensitive to centroid initialization; mitigated here with k-means++ initialization, n_init=10 restarts, and a fixed random_state for reproducibility.
- Centroids are means, so K-Means is sensitive to outliers.
- Only three demographic and score features are used; behavioral data (purchase history, frequency, channel) would produce richer segments.
- Clusters describe current behavior, not causes, and can drift over time, so the segmentation should be refreshed periodically.

## 11. Reproducibility
All random components use random_state=42. Re-running `python customer_segmentation.py` regenerates every figure in `figures/` and this report.
