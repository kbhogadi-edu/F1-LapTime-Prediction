import os
import fastf1
import pandas as pd

os.makedirs("cache", exist_ok=True)
os.makedirs("data", exist_ok=True)

fastf1.Cache.enable_cache("cache")

all_laps = []

years = [2022, 2023, 2024]

for year in years:

    print(f"\n=== {year} ===")

    try:
        schedule = fastf1.get_event_schedule(year)

    except Exception as e:
        print(f"Could not load season {year}: {e}")
        continue

    races = schedule[schedule["RoundNumber"] > 0]

    for _, race in races.iterrows():

        race_name = race["EventName"]
        round_number = race["RoundNumber"]

        try:

            print(f"Loading {year} - {race_name}")

            session = fastf1.get_session(year, round_number, "R")
            session.load()

            laps = session.laps.copy()

            laps["Year"] = year
            laps["Race"] = race_name

            all_laps.append(laps)

            print(f"Collected {len(laps)} laps")

        except Exception as e:

            print(f"Skipped {race_name}")
            print(e)

if len(all_laps) == 0:
    raise ValueError("No laps were collected.")

df = pd.concat(all_laps, ignore_index=True)

filepath = "data/f1_raw_laps.csv"
df.to_csv(filepath, index=False)

print("\nSaved:", filepath)
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())