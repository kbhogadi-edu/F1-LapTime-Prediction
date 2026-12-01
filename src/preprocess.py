import pandas as pd

df = pd.read_csv("data/f1_raw_laps.csv")

print("Original Shape:")
print(df.shape)

cols = [
    "LapTime",
    "LapNumber",
    "Stint",
    "SpeedI1",
    "SpeedI2",
    "SpeedFL",
    "SpeedST",
    "Compound",
    "TyreLife",
    "Team",
    "TrackStatus",
    "Position",
    "Year"
]
df = df[cols]

df = df.dropna()

df["LapTime"] = pd.to_timedelta(df["LapTime"]).dt.total_seconds()

print("\nAfter Cleaning:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

df.to_csv("data/f1_cleaned.csv", index=False)

print("\nSaved data/f1_cleaned.csv")