# Chapter 3 Visuals: The Models Under the Hood

These three real-data illustrations show what your from-scratch models actually learned and how they behave geographically.

---

## 1. What Logistic Regression & Naive Bayes Actually Learned

![Logistic Weights and Naive Bayes Bell Curves](10_ch3_model_weights.png)

* **Left (Logistic Regression Weights):** Shows the exact weights `w_` learned across 2,000 gradient descent epochs. Negative weights (blue, like `elevation`) push the model toward Dry; positive weights (red) push toward Flooded.
* **Middle & Right (Naive Bayes Bell Curves):** The actual Gaussian distributions fitted per class for `elevation` and `rain_3d`. Notice how heavily the Dry and Flooded bell curves overlap on `rain_3d`—meaning rainfall alone poorly separates flooded from dry tiles.

---

## 2. How Each Model Sees the Philippines (2026 Test Set)

![2026 Test Set Maps Across Methods](12_ch3_model_maps.png)

* **Place History (Left):** Cleanly catches flooded tiles (green) with very few orange false alarms.
* **Logistic, KNN, Naive Bayes:** Blanket large portions of Luzon and Visayas in orange false alarms (`242–290` FP vs. Place History's `52` FP).

---

## 3. Real KNN Neighbor Search: Place-Only (3D) vs. All Features (15D)

![KNN Neighbor Search Comparison](11_ch3_knn_neighbors.png)

* **Left (Place Only):** All 5 nearest neighbors come directly from the **same Central Luzon tile** in earlier storms.
* **Right (All 15 Features):** Adding weather and season scatters the 5 nearest neighbors across completely different regions of the Philippines that merely happened to share similar weather numbers.
