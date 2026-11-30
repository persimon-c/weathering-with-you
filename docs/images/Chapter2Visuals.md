# Chapter 2 Visuals: Storm Clusters & Time Splits

These two data-driven illustrations show how the **3,531 rows** and **21 storm clusters** were partitioned across time and space.

---

## 1. Geographic Footprint of Train, Validation, and Test

![Geographic Footprint of Train, Validation, and Test](06_ch2_split_maps.png)

* **Left (Train, 2022–2024):** Covers all **253 tiles** across 13 storm clusters.
* **Middle (Validation, 2025):** Covers **249 tiles** across 5 storm clusters—used to tune settings like the decision threshold $\tau^*$.
* **Right (Test, 2026):** Covers **192 tiles** across 3 storm clusters—locked away until the final evaluation. Notice that every tile in 2026 was already seen in 2022–2024 training (0 unseen tiles).

---

## 2. All 21 Storm Clusters Over Real Time (2022–2026)

![All 21 Storm Clusters Timeline](07_ch2_storm_clusters.png)

* **Top:** Every bar is one real storm cluster (`C01`–`C21`), plotted on its actual calendar dates. The red portion shows how many tile observations flooded inside that storm.
* **Bottom (Zoom on Cluster 21):** Shows how `CLUSTER_GAP = 7` works in practice—9 satellite passes from Aug 6 to Sep 7, 2026 are chained into **Cluster 21** because every consecutive gap is $\le 7$ days.

---

## 3. The 80/20 Class Imbalance Trap (Plain vs. Balanced Accuracy)

![Class Imbalance and Balanced Accuracy Trap](08_ch2_class_imbalance.png)

* **Left:** Flooded tiles are the minority class across every year (`17.0%` train, `18.6%` val, `20.1%` test).
* **Right:** Guessing "Dry" every time gives Majority **81.4% plain accuracy** while catching **0 floods**—which Balanced Accuracy exposes as **50.0%**.

---

## 4. Real 2025 Validation Score Distributions ($\tau = 0.50$ vs. $\tau^*$)

![Validation Score Distributions](09_ch2_score_distributions.png)

* **Place History:** Cleanly pushes dry tiles near `0` and flooded tiles above `0.30`.
* **Gaussian Naive Bayes & KNN:** Scores bunch heavily near `0.0` (and `KNN` only takes 6 discrete values in steps of `0.2`), explaining why shifting $\tau$ down to `0.05` and `0.02` was essential to recover missed floods.

