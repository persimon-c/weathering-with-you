# Chapter 1 Visuals: From Orbit to Dataset Row

These two illustrations explain the physical mechanics of **Chapter 1** (how satellite radar and weather data become the 3,531 rows in `flood_data.csv`).

---

## 1. The Sentinel-1 Satellite Swath Across the Philippines Grid

This map shows an actual descending pass (**Typhoon Egay, 2023-07-29**):

![Sentinel-1 Satellite Swath](02_ch1_satellite_swath.png)

### What this explains:
* **The Orbital Beam (~250 km swath):** Sentinel-1 doesn't photograph the whole country at once. It sweeps across in diagonal swaths.
* **Illuminated vs. Unobserved:** 
  * The **88 tiles** inside the light-blue beam were observed on that date (21 flooded in red, 67 dry in blue).
  * The **165 tiles** outside the swath remained unobserved for that specific pass (dark gray).
* Each row in your dataset represents **one tile during one satellite pass**.

---

## 2. The Data Fusion Pipeline (How a Single Row is Assembled)

This diagram breaks down the four steps that happen for every observed tile:

![Chapter 1 Data Fusion Pipeline](04_ch1_data_fusion.png)

### The 4 Steps in the Code:
1. **Satellite Target Pipeline ([`src/cells.py`](../../src/cells.py)):** PhilSA radar water polygons are clipped to the $0.5^\circ \times 0.5^\circ$ box. The shoelace algorithm calculates flooded area ($77.1\text{ km}^2 \rightarrow 2.53\%$). Because it exceeds the $1.0\%$ threshold, `flooded = 1`.
2. **Topography & Coordinates:** Fixed grid center coordinates (`lat = 15.25`, `lon = 120.75`), average tile elevation (`18.5 m`), and seasonal month angles ($\sin / \cos$).
3. **NASA Weather Windows ([`src/weather.py`](../../src/weather.py)):** Accumulates rainfall backwards from the day before the pass ($1\text{d}, 3\text{d}, 7\text{d}, 14\text{d}, 21\text{d}, 30\text{d}$) plus soil wetness ($0.88$) and humidity ($92.4\%$).
4. **The Merged Row:** The 15 feature values are written into [`data/processed/flood_data.csv`](../../data/processed/flood_data.csv).
