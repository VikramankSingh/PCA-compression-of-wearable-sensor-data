# PCA-Based Compression of Wearable Sensor Data for Movement-Efficiency Visualization (SIH26047)

Compresses multi-channel wearable data (3 IMUs) with PCA and tests whether the
compressed space separates efficient from inefficient movement.

## Dataset
PAMAP2 Physical Activity Monitoring (Reiss & Stricker, 2012), UCI repository:
https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
Download and unzip into `data/raw/` (not stored in this repo).

## Pipeline (src/)
| Script | Purpose |
|---|---|
| data_loader.py | load PAMAP2 protocol files, clean |
| features.py | 5.12 s windows (50% overlap), 8 statistics x 36 channels = 288 features |
| pca_compress.py | efficiency label, PCA, scree and PC scatter plots |
| evaluate.py | per-activity K-means, leave-one-subject-out classifiers |
| diagnostics.py, experiments*.py | label and confound checks, ablations |

## Key results
- PCA: 288 -> 82 features (3.5x) at 95% variance; RMSE 0.222 (145 features / 2.0x / RMSE 0.099 at 99%).
- PC1 (35.5% of variance) = overall movement intensity (accelerometer std/energy, ankle and chest).
- Classifiers (leave-one-subject-out): PCA features perform within ~2 F1 points of raw features.
- Efficiency label v2 (intensity / cardiac cost) is mostly movement intensity (76% agreement).
- Intensity-independent label v3 (heart-rate cost vs expected): near chance (accuracy ~52-54%), cluster ARI ~0.
  Efficiency is not recoverable from IMU features with this proxy.

## Limitations
Efficiency is a proxy, not ground truth. Heart rate lags effort. Only 9 subjects.

## Run
`pip install -r requirements.txt`, then run the scripts in the order above.

## Acknowledgement
Code developed with AI assistance (Claude).