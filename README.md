# CDS3004 Data Mining Group Project - Mining Steam Store Dynamics & Player Reception
**Team Members:** Lam Shing Hin 4591801, Yuen Tak Po 4591916

**GitHub Repository:** https://github.com/Ykk-hub-177/CDS3004GroupProjectGpG/tree/main

## Project Overview

This repository analyses 27,075 Steam games (steam.csv) to understand what makes certain games earn high player ratings (positive_ratio >= 0.80) and how developers can position new releases more effectively. It contains 6 main function: schema auditing and cleaning, domain and multi-hot feature engineering, unsupervised K-Means segmentation, classification with 5-fold stratified cross-validation, Apriori association rule mining, and a probability-banded decision simulation.

---

## Repository Structure & Description

```
├── steam.csv                                          # Raw dataset at repository root (will be copied to /data/raw by script 01)
├── data/
│   ├── raw/
│   │   └── steam.csv
│   └── processed/
│       ├── steam_cleaned.csv                          # Cleaned catalog with midpoints, ratios & log1p features
│       ├── steam_features_full.csv                    # Full engineered feature dataset 
│       ├── steam_classification_ready.csv             # Eligible games (total_reviews >= 20), leakage-free 
│       ├── steam_features_clustered.csv               # Full dataset with K-Means cluster assignments 
│       └── steam_classification_ready_clustered.csv     # Classification dataset with cluster_id included
├── outputs/
│   ├── kmeans_selection_metrics.csv                   # Inertia and sampled silhouette scores
│   ├── steam_cluster_profiles.csv                     # Cluster sizes, shares, and feature means/medians (K = 2)
│   ├── classification_cv_metrics.csv                  # 5-fold stratified CV mean & std metrics
│   ├── classification_cv_oof_metrics.csv              # Out-of-fold (OOF) aggregate evaluation metrics
│   ├── association_rules.csv                          # 912 filtered Apriori association rules
│   ├── new_game_decisions.csv                         # Triage simulation across 5 hypothetical game profiles
│   └── figures/
│       ├── price_distribution.png                     # Histogram of log1p(price) across all 27,075 games
│       ├── high_reception_by_release_year.png         # High-reception rate & eligible game counts by year
│       ├── high_reception_by_genre.png                # High-reception share across top 10 genres
│       ├── playtime_vs_owners_by_reception.png        # log1p(average_playtime) vs. log1p(owners_midpoint)
│       ├── kmeans_selection.png                       # Elbow (inertia) and sampled silhouette plots
│       ├── steam_cluster_profiles.png                 # Heatmap of standardized K-Means cluster centers
│       ├── classification_cv_confusion_matrices.png   # 2×2 OOF confusion matrices (DT vs. RF, with/without cluster_id)
│       ├── association_rules_summary.png              # Horizontal bar chart of top 15 rules ranked by lift
│       └── new_game_decisions.png                     # Predicted reception probabilities and triage thresholds
├── src/
│   ├── 01_place_steam_csv.py                          # Copies root steam.csv into data/raw/steam.csv
│   ├── 02_clean_steam.py                              # Parses dates, midpoints, review targets & log1p columns
│   ├── 03_feature_engineering_2.py                    # Engineers 29 features & outputs leakage-free split
│   ├── 04_eda_visualization.py                        # Generates 4 exploratory figures
│   ├── 05_clustering_kmeans.py                        # Selects K via sampled silhouette & builds cluster profiles
│   ├── 06_classification_cv.py                        # Evaluates DT and RF under 5-fold StratifiedKFold CV
│   ├── 07_association_rules.py                        # Mines 912 Apriori association rules on booleanized features
│   └── 08_decision_simulation.py                      # Trains full RF pipeline & scores 5 hypothetical game profiles
└── README.md
```

---

## How to Run

1. **Install dependencies:**

   ```bash
   pip install pandas numpy scikit-learn mlxtend matplotlib
   ```

2. **Place `steam.csv` in the repository root and run scripts `01` to `08` in order:**
   ```bash
   python src/01_place_steam_csv.py
   python src/02_clean_steam.py
   python src/03_feature_engineering_2.py
   python src/04_eda_visualization.py
   python src/05_clustering_kmeans.py
   python src/06_classification_cv.py
   python src/07_association_rules.py
   python src/08_decision_simulation.py
   ```

---

## Limitations
**Snapshot Scope:** Covers 1997–2019; excludes <20-review titles.

**Coarse Owners:** Interval midpoints mask exact unit sales.

**Post-Launch Inputs:** Playtime requires estimates for new games.

**Probabilistic Output:** 0.708 ROC-AUC guides triage, not certainty.
