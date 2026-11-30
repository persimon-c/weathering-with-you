# Chapter 4 Visuals: Results, Bootstrap, & Error Analysis

These three data-driven charts visualize the final findings from the 2025 validation set and the locked 2026 test set.

---

## 1. Validation vs. Test Performance & Cluster Bootstrap Intervals

![Validation vs Test and Bootstrap CIs](13_ch4_bootstrap_and_test.png)

* **Left:** Place History improved from `85.7%` (validation) to `89.6%` (2026 test), while all three learned models dropped (`−3.7%` to `−5.2%`).
* **Right:** Paired cluster bootstrap (`B=1,000` storm-cluster draws) shows every 95% confidence interval for Balanced Accuracy and Macro F1 lies strictly below `0`, confirming that every learned model trails Place History.

---

## 2. Per-Cluster 2026 Test Scores & Error Counts

![Per-Cluster 2026 Test and Error Counts](14_ch4_per_cluster_test.png)

* **Left:** Place History ranked 1st in all three 2026 storm clusters (`C19: 94.9%`, `C20: 91.7%`, `C21: 89.1%`).
* **Right:** On the 578 test rows, the weather models produced **242–290 false alarms** compared to Place History's **52**.

---

## 3. Error Rates by Elevation Band (2025 Validation, $\tau = 0.50$)

![Error Rates by Elevation Band](15_ch4_elevation_errors.png)

* **Left (False Alarm Rate):** Above `500 m`, Logistic Regression (`86%`) and Naive Bayes (`84%`) raised false alarms on nearly every dry mountain tile when heavy rain fell, while Place History stayed at `11%`.
* **Right (Missed Flood Rate):** Below `100 m`, weather models at the default threshold missed `80–100%` of lowland floods.
