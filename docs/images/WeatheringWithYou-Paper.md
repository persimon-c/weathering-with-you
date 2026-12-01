# Geography Over Meteorology: Predicting Satellite-Detected Flood Inundation in the Philippines from Scratch

**Group:** Weathering With You  
**Authors:** Simone Pauline M. Dagondon, Andrew Qlyve Paul C. Bundoc, Juan Carlos J. Bernardino, Nicholas O. Pacoma  
**Course:** CMSC 170 — Introduction to Artificial Intelligence (University of the Philippines Los Baños)  
**Repository:** https://github.com/persimon-c/weathering-with-you  
**Project Page:** https://persimon-c.github.io/weathering-with-you/

---

## Abstract

Timely flood extent prediction during tropical cyclones is critical for disaster response across the Philippine archipelago. In this study, we formulate flood prediction as a binary classification task over $0.5^\circ \times 0.5^\circ$ spatial grid tiles ($\approx 55 \times 55\text{ km}$) using Synthetic Aperture Radar (SAR) flood extent maps from the Philippine Space Agency (PhilSA) paired with NASA POWER daily meteorology and topography. Strictly adhering to from-scratch implementation rules (Python standard library and NumPy only, with no Pandas or Scikit-learn), we build and compare three baselines (Majority, Rain Rule, Place History) and three machine learning classifiers (Gaussian Naive Bayes, L2-regularized Logistic Regression, and K-Nearest Neighbors) across **3,531 tile observations** spanning **253 grid cells** and **21 storm clusters** from 2022 to 2026. Using a leak-free temporal storm-cluster split (2022–2024 train, 2025 validation, quarantined 2026 test) and fair 18-point decision-threshold tuning ($\tau^*$), we find that **a simple Place History baseline decisively outperforms every weather-based learned model**. On the locked 2026 test set, Place History achieves **0.8963 Balanced Accuracy** (0.8489 Macro F1, 0.9375 ROC AUC) and ranks first in every storm cluster, whereas Logistic Regression (0.6648), KNN (0.6282), and Gaussian Naive Bayes (0.6172) raise roughly five times as many false alarms (242–290 vs. 52). Across the five validation storm clusters, all three learned models scored below Place History on balanced accuracy and macro F1. For both metrics, every paired 95% bootstrap interval for the difference (learned model minus Place History) fell below zero. Feature ablation and elevation error analyses reveal why: at a $0.5^\circ$ scale, terrain and drainage susceptibility dominate antecedent rainfall, and adding nine weather dimensions dilutes spatial neighborhood matching in KNN.

---

## 1. Introduction & Motivation

Every year, typhoons and monsoon troughs trigger severe flooding across the Philippines. Disaster responders need to know which areas will inundate when a storm approaches. A natural hypothesis is that recent rainfall accumulation, humidity, soil saturation, and location can train machine learning classifiers to predict flooding ahead of time.

To test this hypothesis rigorously, we ask: **Can from-scratch machine learning models trained on antecedent NASA weather and location data outperform simple geographic and rainfall baselines when predicting future satellite-detected floods?**

Under course constraints, high-level data and machine learning libraries (Pandas, Scikit-learn, PyTorch, TensorFlow, XGBoost) are prohibited. Every component of our pipeline—shapefile parsing, polygon area integration, weather caching, standardization, classifiers, evaluation metrics, threshold sweeps, and cluster bootstrapping—was implemented from scratch in pure Python and NumPy.

---

## 2. Data & Problem Formulation

### 2.1 Spatial Discretization & Satellite Target

Ground-truth flood labels come from Philippine Space Agency (PhilSA) Sentinel-1 SAR flood extent shapefiles hosted on the Humanitarian Data Exchange (CC BY). Because SAR penetrates dense storm clouds, it captures surface water during active typhoons. We discretize the Philippine landmass into **253 active $0.5^\circ \times 0.5^\circ$ grid tiles** ($\approx 55 \times 55\text{ km}$ each).

![Philippine 253-Tile Grid: Flood Frequency vs Elevation](01_ch1_philippines_grid_map.png)

Each dataset row represents one tile during one Sentinel-1 pass. A tile appears in the dataset for that pass only if at least one mapped flood polygon is assigned to it.

![Sentinel-1 Orbital Swath Coverage](02_ch1_satellite_swath.png)

The pipeline estimates each flood polygon's area using the shoelace formula with a latitude correction. It assigns the polygon's full area to the tile containing the center of its bounding box. For each tile and pass, the pipeline sums the assigned areas and divides by the whole tile area, including sea. A recorded row receives `flooded = 1` when the resulting share exceeds 1% and `flooded = 0` when the share is 1% or less.

![Anatomy of a 0.5-Degree Grid Tile](03_ch1_tile_anatomy.png)

### 2.2 Meteorological, Topographic, & Seasonal Features

For each of the 253 tile centers `(lat, lon)`, `src/weather.py` fetches daily meteorology from the **NASA POWER** API (`PRECTOTCORR` corrected precipitation, `GWETROOT` root-zone soil wetness, `RH2M` relative humidity, `T2M` air temperature, and elevation).

To prevent temporal data leakage, all weather windows strictly end on **the day before** the satellite pass (`scripts/build_dataset.py`). This ensures no post-pass rainfall leaks into the input features. Each row combines **14 raw features** plus **1 missing-soil indicator** generated during preprocessing (`src/preprocess.py`):

1. **Geography & Terrain (3):** `lat`, `lon`, and `elevation` (meters above sea level).
2. **Antecedent Rain Sums (6):** Cumulative rainfall over `1`, `3`, `7`, `14`, `21`, and `30` days prior to the pass (`rain_1d` through `rain_30d`).
3. **Ground & Atmospheric State (3 + 1 flag):** Day-before `humidity`, `temperature`, and `soil_wetness`. Nine coastal/ocean-edge tiles lack NASA land soil values; `src/preprocess.py` imputes the training median and appends a binary `soil_wetness_missing` flag.
4. **Cyclical Seasonality (2):** `month_sin` and `month_cos` encode the calendar month on a unit circle so December and January sit adjacent across monsoon transitions.

![Chapter 1 Data Fusion Pipeline](04_ch1_data_fusion.png)

Visualizing a single major storm pass (`2026-08-14`, peak 30-day rainfall `1,118 mm`) immediately highlights the physical challenge: steep Northern Luzon mountain tiles received over `800–1,100 mm` of rain yet stayed dry (`flooded = 0`), whereas flat Central Luzon basins flooded under moderate rainfall (`250–350 mm`).

![30-Day Rainfall vs Satellite Ground Truth Flood Map](05_ch1_rain_vs_flood_map.png)

---

## 3. Experimental Setup & Evaluation Protocol

### 3.1 Storm-Clustered Temporal Split

Randomly shuffling satellite passes leaks storm identity: adjacent days of the same typhoon would appear in both training and test sets. To prevent this, `scripts/build_dataset.py` chains passes separated by `CLUSTER_GAP <= 7` days into **21 storm clusters** (`C01`–`C21`) and partitions the **3,531 rows** strictly forward in time:

- **Train (2022–2024):** `1,966` rows across `13` storm clusters (`C01`–`C13`, `17.0%` flooded).
- **Validation (2025):** `987` rows across `5` storm clusters (`C14`–`C18`, `18.6%` flooded). Used for hyperparameter selection (`k=5` for KNN) and threshold tuning ($\tau^*$).
- **Test (2026):** `578` rows across `3` storm clusters (`C19`–`C21`, `20.1%` flooded). Quarantined behind a strict code-freeze gate in `scripts/evaluate_test.py` and scored **once**.

![Geographic Footprint of Train, Validation, and Test Splits](06_ch2_split_maps.png)

![All 21 Storm Clusters Across Time (2022–2026)](07_ch2_storm_clusters.png)

Preprocessing statistics (soil median, feature means, and standard deviations) are computed exclusively on `train` and applied unchanged to `val` and `test`.

### 3.2 Class Imbalance & Evaluation Metrics

Because ~80% of observations are dry, standard classification accuracy is deceptive: predicting `0` for every row achieves `81.4%` validation accuracy and `79.9%` test accuracy while catching zero floods. In `src/metrics.py`, we evaluate all methods using:

- **Balanced Accuracy:** $\frac{1}{2}(\text{Recall} + \text{Specificity})$, placing Majority at `0.5000`.
- **Macro F1:** Unweighted average of positive-class F1 and negative-class F1.
- **ROC AUC:** Threshold-independent pairwise ranking accuracy across all scores.

![Class Imbalance and Plain vs Balanced Accuracy Trap](08_ch2_class_imbalance.png)

### 3.3 Fair Decision-Threshold Tuning ($\tau$)

Under class imbalance, a default cutoff of $\tau = 0.50$ severely penalizes probabilistic models whose scores cluster near zero (Naive Bayes missed 146/184 validation floods; KNN missed 150/184). Using `scripts/run_threshold_tuning.py`, every $\tau$-tunable classifier was swept across the same 18-point grid $\tau \in \{0.02, 0.05, 0.10, \dots, 0.90\}$ on **2025 validation**, selecting $\tau^*$ to maximize Balanced Accuracy (ties broken toward lower $\tau$ to favor recall):

- **Place History:** $\tau^* = 0.30$
- **Logistic Regression:** $\tau^* = 0.45$
- **Gaussian Naive Bayes:** $\tau^* = 0.05$
- **KNN ($k=5$):** $\tau^* = 0.02$ (tied plateau across $0.02\text{--}0.20$)

![2025 Validation Score Distributions by Class](09_ch2_score_distributions.png)

### 3.4 Paired Cluster Bootstrap & Reproducibility

Because observations within a typhoon are correlated, `src/metrics.py::cluster_bootstrap` resamples **whole validation storm clusters** with replacement ($B = 1{,}000$ draws, seed `0`), computing paired differences $\Delta = \text{Metric}_{\text{learned}} - \text{Metric}_{\text{place history}}$ on identical cluster draws. The entire validation pipeline is reproducible in one command via `python scripts/run_all.py`, which runs `187` unit tests and verifies `8` committed result tables against SHA-256 checksums.

---

## 4. Methods (From-Scratch Implementations)

### 4.1 Baselines (`src/baselines.py`)

1. **Majority:** Predicts `0` everywhere; exports training flood prevalence (`0.1699`) as a constant score.
2. **Rain Rule:** Predicts flooding when `rain_3d` exceeds a single cutoff (`50.98 mm`) chosen to maximize training Balanced Accuracy.
3. **Place History:** Ignores weather completely. Computes each tile's empirical flood rate in 2022–2024 training (`flooded / total`) and predicts `1` when that rate meets $\tau^* = 0.30$.

### 4.2 Gaussian Naive Bayes (`src/models/naive_bayes.py`)

Models each continuous feature as an independent Gaussian within each class in log-space with `var_floor = 1e-9` and log-sum-exp normalization. Crucially, Naive Bayes uses **14 features** (dropping `soil_wetness_missing` via `without_missing_flag` in `src/experiments.py`), because a binary indicator with near-zero variance in one class produces an extreme Gaussian spike that overwhelms all meteorological features.

### 4.3 Logistic Regression (`src/models/logistic.py`)

Trained with full-batch gradient descent (`lr = 0.1`, `epochs = 2000`, L2 penalty `reg = 0.01` on weights only, numerically stable piecewise `_sigmoid`, `seed = 42`) using `class_weight = "balanced"` to up-weight rare flooded rows. Across seeds `0–9`, validation Balanced Accuracy is invariant (`0.716786`, $\sigma = 0.000000$).

![Logistic Regression Weights and Gaussian Naive Bayes Bell Curves](10_ch3_model_weights.png)

### 4.4 K-Nearest Neighbors (`src/models/knn.py`)

Stores standardized training vectors and computes exact Euclidean distances via vectorized matrix algebra ($\|a\|^2 + \|b\|^2 - 2ab$) with stable tie-breaking. At prediction time ($k = 5$), the score is the flooded fraction among the 5 closest training rows ($\{0.0, 0.2, \dots, 1.0\}$).

![KNN Neighbor Search: Place-Only vs All 15 Features](11_ch3_knn_neighbors.png)

---

## 5. Results

### 5.1 2025 Validation & Paired Cluster Bootstrap

On 2025 validation (`987` rows, `5` clusters), Place History leads all methods on every metric, and every paired bootstrap 95% confidence interval excludes zero (`comparison_validation_final.csv`):

| Method | $\tau^*$ | BalAcc | $\Delta$ BalAcc [95% CI] | Macro F1 | $\Delta$ Macro F1 [95% CI] | ROC AUC |
|---|---:|---:|---|---:|---|---:|
| **Place history** | `0.30` | **`0.8566`** | reference | **`0.8133`** | reference | **`0.9069`** |
| Logistic regression | `0.45` | `0.7168` | `−0.140 [−0.210, −0.088]` | `0.6385` | `−0.175 [−0.277, −0.128]` | `0.7524` |
| KNN ($k=5$) | `0.02` | `0.6647` | `−0.192 [−0.242, −0.157]` | `0.5505` | `−0.263 [−0.325, −0.226]` | `0.7066` |
| Gaussian Naive Bayes | `0.05` | `0.6591` | `−0.198 [−0.246, −0.129]` | `0.5368` | `−0.277 [−0.330, −0.191]` | `0.6866` |

### 5.2 Feature-Group Ablations

Evaluating models on nested feature subsets (`results/tables/feature_groups.csv`, untuned default cutoff) demonstrates **feature dilution**:

| Model | Place Only (BalAcc) | Place + Weather (BalAcc) | Place + Weather + Season (BalAcc) |
|---|---:|---:|---:|
| **KNN ($k=5$)** | **`0.7952`** (ROC AUC `0.9102`) | `0.5985` | `0.5675` |
| Logistic Regression | `0.5955` | `0.6679` | `0.7076` |
| Gaussian Naive Bayes | `0.5143` | `0.5360` | `0.5404` |

When restricted to location and elevation, KNN's nearest neighbors come from the same tile's storm history (`0.7952` untuned; `~0.854` tuned). Adding nine weather dimensions scatters nearest neighbors across unrelated islands that merely share similar rainfall numbers.

### 5.3 Locked 2026 Test Evaluation

On the quarantined 2026 test set (`578` rows, `116` flooded, `3` clusters), Place History improved to **`0.8963` Balanced Accuracy**, while all three learned models degraded (`comparison_test.csv`):

| Method | $\tau^*$ | BalAcc | Macro F1 | Precision | Recall | ROC AUC | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Place history** | `0.30` | **`0.8963`** | **`0.8489`** | **`0.6688`** | **`0.9052`** | **`0.9375`** | `105` | `410` | **`52`** | **`11`** |
| Logistic regression | `0.45` | `0.6648` | `0.5314` | `0.2903` | `0.8534` | `0.7224` | `99` | `220` | `242` | `17` |
| KNN ($k=5$) | `0.02` | `0.6282` | `0.5075` | `0.2706` | `0.7931` | `0.6815` | `92` | `214` | `248` | `24` |
| Gaussian Naive Bayes | `0.05` | `0.6172` | `0.4622` | `0.2564` | `0.8621` | `0.6633` | `100` | `172` | `290` | `16` |
| Rain rule (`50.98 mm`) | — | `0.5723` | `0.5000` | `0.2466` | `0.6207` | `0.6023` | `72` | `242` | `220` | `44` |
| Majority | — | `0.5000` | `0.4442` | `0.0000` | `0.0000` | `0.5000` | `0` | `462` | `0` | `116` |

![2026 Test Prediction Maps Across All Methods](12_ch3_model_maps.png)

![Validation vs Test Performance and Cluster Bootstrap CIs](13_ch4_bootstrap_and_test.png)

Across the three individual 2026 storm clusters (`C19`: `53` rows, `C20`: `66` rows, `C21`: `459` rows = `79.4%` of test), Place History placed **first in every storm** (`0.9490`, `0.9174`, `0.8911`), leading the best learned model by at least `0.14` Balanced Accuracy in each cluster.

![Per-Cluster 2026 Test Scores and Error Counts](14_ch4_per_cluster_test.png)

![Place History 2025 Validation Map](17_ch4_validation_map.png)

![Place History 2026 Test Map](18_ch4_test_map.png)

---

## 6. Discussion & Error Analysis

### 6.1 Topography Dominates Antecedent Rainfall

Breaking down validation errors by elevation (`results/tables/error_groups.csv`, default `0.5` cutoff) explains why weather models generated ~5× as many false alarms:

- **Highland False Alarms ($\ge 500\text{ m}$):** Logistic Regression (`86.4%` FPR) and Gaussian Naive Bayes (`84.1%` FPR) falsely flagged nearly every dry mountain tile when heavy orographic rain fell, whereas Place History stayed at `11.4%` FPR. Water sheds down steep terrain rather than pooling.
- **Lowland Misses ($< 100\text{ m}$):** At `0.50`, Naive Bayes (`91.3%` FNR) and Logistic Regression (`80.4%` FNR) missed most lowland floods when local rainfall was moderate, because flat river basins accumulate upstream runoff.

![Error Rates by Elevation Band](15_ch4_elevation_errors.png)

![Geographic Error Patterns Across the Philippines](16_ch4_geographic_error_map.png)

### 6.2 Why Simple Geography Won

At $0.5^\circ \times 0.5^\circ$ tile resolution across the Philippine archipelago, **static flood susceptibility**—dictated by flat alluvial plains, river basins (Central Luzon, Cagayan Valley, Cotabato Basin), and coastal topography—is far more predictive than noisy regional rainfall estimates. A global linear boundary (Logistic Regression) cannot easily memorize hundreds of localized basin-versus-ridge boundaries, and unweighted Euclidean distance (KNN) lets nine weather columns drown out coordinates.

---

## 7. Limitations & Future Work

1. **Zero Unseen Tiles in 2026:** Every tile present in the 2026 test set appeared in 2022–2024 training. Thus, our test measures generalization to **future storms in known locations**, not to completely unmapped tiles. A $2^\circ \times 2^\circ$ spatial block-holdout experiment is needed to test spatial extrapolation.
2. **Coarse Meteorological Grid:** NASA POWER models weather on a $0.5^\circ \times 0.625^\circ$ grid rather than local rain-gauge stations, smoothing out localized cloudbursts.
3. **Satellite Radar Blind Spots:** PhilSA notes that Sentinel-1 SAR underestimates flooding inside dense urban centers and heavy vegetation, and can detect standing water in irrigated rice paddies as flooding.
4. **Coarse Bootstrap Sample Size:** The 2025 validation split contains `5` storm clusters of uneven size (Kish effective number `3.42`, `126` distinct resamples), making bootstrap intervals a secondary summary alongside per-cluster evidence.
5. **Promising Extensions:** Weighting KNN features so weather cannot overpower coordinates, or feeding `place_history` as an explicit feature into Logistic Regression to measure whether weather provides incremental lift once baseline susceptibility is known.

---

## 8. Conclusion

Across both 2025 validation (`0.8566`) and the quarantined 2026 test set (`0.8963`), a tile's own historical flood frequency predicts satellite-detected flooding far better than Gaussian Naive Bayes (`0.6172`), Logistic Regression (`0.6648`), or K-Nearest Neighbors (`0.6282`) trained on antecedent weather and geography. In Philippine flood mapping at a $0.5^\circ$ grid scale, **where a tile sits on the landscape matters substantially more than how much rain fell over the preceding days**.

---

## References & AI Disclosure

- **Flood Labels:** Philippine Space Agency (PhilSA), Sentinel-1 Flood Extent Maps, Humanitarian Data Exchange (CC BY 4.0).
- **Meteorology & Elevation:** NASA Langley Research Center (LaRC) POWER Project, Daily Agroclimatology (`PRECTOTCORR`, `GWETROOT`, `RH2M`, `T2M`).
- **Methods & Evaluation Literature:** Cover & Hart (1967) *Nearest neighbor pattern classification*; Domingos & Pazzani (1997) *On the optimality of the simple Bayesian classifier*; Hosmer et al. (2013) *Applied Logistic Regression*; Fawcett (2006) *An introduction to ROC analysis*; Efron & Tibshirani (1993) *An Introduction to the Bootstrap*.
- **AI Tool Disclosure:** AI coding assistants (Claude, ChatGPT, GitHub Copilot, Gemini) were consulted for boilerplate scripting, plotting templates, code review, and documentation drafting. All core model, metric, and preprocessing code was written and verified by the group, and every reported number comes directly from the committed result tables.
