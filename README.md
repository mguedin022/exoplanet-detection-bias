# Exoplanet Detection Bias

**Does the way we find exoplanets bias which ones we know about?**

**Finding:** Using only orbital period and radius, a k-NN classifier (k = 1\) identifies how a planet was discovered 87.4% of the time, versus 80.0% for always guessing "Transit". Most mistakes are close-in giant planets, which both transit and radial-velocity surveys find.

![Period vs radius](figures/period_vs_radius.png)

## Data

NASA Exoplanet Archive, Planetary Systems Composite Parameters table (`pscomppars`), pulled Dec 24, 2026 via the archive's TAP service. 6,488 confirmed planets; 6,083 with both orbital period and radius.

## Method

1. Cleaned the table: grouped methods with fewer than 50 planets into "Other", log-transformed period and radius, dropped rows missing either.  
2. Explored where each method's planets sit in period-radius space and how discoveries per year changed (Kepler, TESS).  
3. Wrote k-NN from scratch in NumPy (features: log period, log radius), standardized using the training set only, 80/20 stratified split. Picked k = 1 by balanced accuracy on a validation split. Checked against scikit-learn: identical predictions on every test planet.

## Results

|  | Accuracy | Balanced accuracy |
| :---- | :---- | :---- |
| Baseline (always "Transit") | 80.0% | 25.0% |
| k-NN (k = 1\) | 87.4% | 54.6% |



Recall by method (test set): Transit 894/961 (93%), Radial Velocity 153/234 (65%), Imaging 3/5, Microlensing 0/2.

![Confusion matrix](figures/confusion_matrix.png)



My from-scratch version predicts the test set in about 0.5 s; scikit-learn takes about 7 ms, roughly 70x faster, because it runs compiled code and a smarter neighbor search instead of a Python loop.

![Discoveries per year](figures/discoveries_per_year.png)
## What it means

Transits favor small planets on short orbits, because a planet has to pass in front of its star, and that gets less likely the farther out it orbits. Radial velocity favors heavy planets and reaches longer orbits. So the known catalog leans toward close-in planets, and the two methods overlap on close-in giants, which is exactly where the model gets confused. A second bias: microlensing and imaging find distant planets, but very few of them have both a period and a radius in the table, so the model barely sees them.



## Caveats

- Imaging and microlensing have only 7 test planets combined, so their scores are mostly noise.  
- Classes are very imbalanced, so accuracy alone flatters the model; that's why balanced accuracy is reported.  
- Radii in the composite table are often calculated from mass when no measurement exists. This likely affects many radial-velocity planets, so part of the model's accuracy may reflect how radii were estimated rather than a true detection bias. I haven't tested this.
- k = 1 was chosen on one validation split, not cross-validation.



## Next steps

Add distance and host star mass as features, use cross-validation to pick k, and weight classes to help the rare methods.

## Run it

Open `exoplanet_detection_bias.ipynb` in Jupyter or Google Colab and run all cells. The first run downloads the data into `data/`.

Requirements: pandas, numpy, matplotlib, scikit-learn.
