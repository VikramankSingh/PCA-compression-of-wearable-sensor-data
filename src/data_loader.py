from pathlib import Path
import pandas as pd

IMUS = ["hand", "chest", "ankle"]
IMU_COLS = (["temp"]
            + [f"acc16_{a}" for a in "xyz"]
            + [f"acc6_{a}" for a in "xyz"]
            + [f"gyro_{a}" for a in "xyz"]
            + [f"mag_{a}" for a in "xyz"]
            + [f"orient_{i}" for i in range(4)])
COLUMNS = ["timestamp", "activity_id", "heart_rate"] + \
          [f"{imu}_{c}" for imu in IMUS for c in IMU_COLS]


def load_subject(path, subject_id):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df["subject"] = subject_id
    df = df.interpolate(limit_direction="both")      # fill HR / sensor dropouts
    df = df[df["activity_id"] != 0]                  # drop transient rows
    drop = [c for c in df.columns if "orient_" in c or c.endswith("_temp")]
    return df.drop(columns=drop).reset_index(drop=True)


def load_all(folder="data/raw/PAMAP2_Dataset/Protocol"):
    files = sorted(Path(folder).glob("subject*.dat"))
    frames = [load_subject(p, int(p.stem[-3:])) for p in files]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = load_all()
    print(df.shape)
    print(df["activity_id"].value_counts().sort_index())
    df.to_pickle("data/processed/pamap2_clean.pkl")