import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft, rfftfreq

FS, WIN = 100, 512          # 100 Hz, 5.12 s windows
STEP = WIN // 2             # 50% overlap
SENSOR_KEYS = ("acc16", "acc6", "gyro", "mag")


def window_stats(W):
    """W: (n_windows, WIN, n_channels) -> dict of (n_windows, n_channels) arrays."""
    centered = W - W.mean(axis=1, keepdims=True)
    q75, q25 = np.percentile(W, [75, 25], axis=1)
    spec = np.abs(rfft(centered, axis=1)) ** 2
    freqs = rfftfreq(W.shape[1], 1 / FS)
    p = spec / (spec.sum(axis=1, keepdims=True) + 1e-12)
    return {
        "mean": W.mean(axis=1),
        "std": W.std(axis=1),
        "min": W.min(axis=1),
        "max": W.max(axis=1),
        "energy": (W ** 2).mean(axis=1),
        "iqr": q75 - q25,
        "domfreq": freqs[spec.argmax(axis=1)],
        "specent": -(p * np.log(p + 1e-12)).sum(axis=1),
    }


def build_features(df):
    sensor_cols = [c for c in df.columns if any(k in c for k in SENSOR_KEYS)]
    # new segment whenever subject or activity changes
    seg_id = (df["subject"].ne(df["subject"].shift())
              | df["activity_id"].ne(df["activity_id"].shift())).cumsum()
    feats, metas = [], []
    for _, seg in df.groupby(seg_id):
        if len(seg) < WIN:
            continue
        X = seg[sensor_cols].to_numpy(dtype=np.float64)
        W = sliding_window_view(X, WIN, axis=0)[::STEP].swapaxes(1, 2)
        hr = sliding_window_view(seg["heart_rate"].to_numpy(), WIN)[::STEP]
        stats = window_stats(W)
        cols = {f"{c}_{name}": arr[:, i]
                for name, arr in stats.items()
                for i, c in enumerate(sensor_cols)}
        feats.append(pd.DataFrame(cols))
        metas.append(pd.DataFrame({
            "subject": seg["subject"].iloc[0],
            "activity_id": seg["activity_id"].iloc[0],
            "hr_mean": hr.mean(axis=1),
        }))
    return (pd.concat(feats, ignore_index=True),
            pd.concat(metas, ignore_index=True))


if __name__ == "__main__":
    df = pd.read_pickle("data/processed/pamap2_clean.pkl")
    X, meta = build_features(df)
    print("features:", X.shape)
    print(meta.groupby("subject").size())
    print("NaNs:", int(X.isna().sum().sum()))
    X.to_pickle("data/processed/features.pkl")
    meta.to_pickle("data/processed/meta.pkl")
