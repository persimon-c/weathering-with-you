# Chapter 1 Visuals: From Orbit to Dataset Row

These two illustrations explain the physical mechanics of **Chapter 1** (how satellite radar and weather data become the 3,531 rows in `flood_data.csv`).

---

## 1. The Sentinel-1 Satellite Swath Across the Philippines Grid

This map shows an actual descending pass (**Typhoon Egay, 2023-07-29**):

![Sentinel-1 Satellite Swath](02_ch1_satellite_swath.png)

### What this explains:
* **The Orbital Beam (~250 km swath):** Sentinel-1 doesn't photograph the whole country at once. It sweeps across in diagonal swaths.
* **Illuminated vs. Unobserved:** 
  * **Tiles recorded for this pass:** On July 29, 2023, the dataset contains 88 tiles. Of these, 21 had mapped flood area above 1% of the tile area, and 67 had mapped flood area at or below 1%.
  * The other 165 tiles have no row for this pass. The CSV alone cannot tell us whether the satellite observed them.

---

## 2. The Data Fusion Pipeline (How a Single Row is Assembled)

This diagram breaks down the four steps that happen for every observed tile:

![Chapter 1 Data Fusion Pipeline](04_ch1_data_fusion.png)

### The 4 Steps in the Code:
1. **Satellite Target Pipeline ([`src/cells.py`](../../src/cells.py)).** Each flood polygon contributes its full estimated area to the tile containing the center of its bounding box. For each satellite pass, the code sums the polygon areas assigned to each tile and divides by the tile's total area, including sea. A recorded tile receives `flooded = 1` when this share exceeds 1%. A share of exactly 1% receives `flooded = 0`.
2. **Topography & Coordinates:** Fixed grid center coordinates (`lat = 15.25`, `lon = 120.75`), elevation at the tile center (`18.5 m`), and seasonal month angles ($\sin / \cos$).
3. **NASA Weather Windows ([`src/weather.py`](../../src/weather.py)):** Accumulates rainfall backwards from the day before the pass ($1\text{d}, 3\text{d}, 7\text{d}, 14\text{d}, 21\text{d}, 30\text{d}$) plus soil wetness ($0.88$) and humidity ($92.4\%$).
4. **The Merged Row.** The dataset builder writes 14 input features to [`data/processed/flood_data.csv`](../../data/processed/flood_data.csv). Preprocessing later creates the `soil_wetness_missing` indicator for logistic regression and KNN.
