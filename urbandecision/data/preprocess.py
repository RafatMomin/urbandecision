"""Clean NYC TLC yellow-taxi trips and build the tables the simulator needs.

Outputs (data/processed/):
  zones.parquet       LocationID, borough, zone, centroid (EPSG:2263 feet + lon/lat)
  clean_<month>.parquet  per-month cleaned trips (cached, done-marker per shard)
  demand.parquet      (date, bucket15, pu, do) -> n trips   [all months]
  od_stats.parquet    (pu, do) -> median duration/distance/fare, n   [training months only]
  hour_speed.parquet  hour -> travel-time multiplier relative to the daily median [training months]

Run:  python -m urbandecision.data.preprocess
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
TRAIN_MONTHS = ["2024-03", "2024-04"]
UNKNOWN_ZONES = {264, 265}  # "Unknown" / "Outside of NYC" in the TLC lookup


def build_zones() -> pd.DataFrame:
    import geopandas as gpd

    shp = glob.glob(str(RAW / "taxi_zones" / "**" / "*.shp"), recursive=True)[0]
    gdf = gpd.read_file(shp)
    gdf = gdf.dissolve(by="LocationID", as_index=False)  # a few zones are multi-row
    cen = gdf.geometry.centroid
    lonlat = gpd.GeoSeries(cen, crs=gdf.crs).to_crs(4326)
    lookup = pd.read_csv(RAW / "taxi_zone_lookup.csv")
    z = pd.DataFrame(
        {
            "LocationID": gdf["LocationID"].astype(int),
            "x_ft": cen.x.values,
            "y_ft": cen.y.values,
            "lon": lonlat.x.values,
            "lat": lonlat.y.values,
        }
    ).merge(lookup[["LocationID", "Borough", "Zone"]], on="LocationID", how="left")
    z = z.rename(columns={"Borough": "borough", "Zone": "zone"})
    return z.sort_values("LocationID").reset_index(drop=True)


def clean_month(month: str, valid_zones: set[int]) -> pd.DataFrame:
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "fare_amount",
    ]
    df = pd.read_parquet(RAW / f"yellow_tripdata_{month}.parquet", columns=cols)
    n0 = len(df)
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    pu, do = df["tpep_pickup_datetime"], df["tpep_dropoff_datetime"]
    dur = (do - pu).dt.total_seconds() / 60.0
    ok = (
        (pu >= start)
        & (pu < end)  # bad timestamps (records from other years/months)
        & (dur > 1.0)
        & (dur < 180.0)
        & (df["trip_distance"] > 0.0)  # zero-distance trips
        & (df["trip_distance"] < 100.0)
        & (df["fare_amount"] > 0.0)
        & (df["fare_amount"] < 500.0)
        & df["PULocationID"].isin(valid_zones)  # unknown zones
        & df["DOLocationID"].isin(valid_zones)
    )
    speed = df["trip_distance"] / (dur / 60.0)
    ok &= speed < 80.0  # physically implausible
    out = pd.DataFrame(
        {
            "pickup": pu[ok].values,
            "pu": df.loc[ok, "PULocationID"].astype("int16").values,
            "do": df.loc[ok, "DOLocationID"].astype("int16").values,
            "duration_min": dur[ok].astype("float32").values,
            "distance_mi": df.loc[ok, "trip_distance"].astype("float32").values,
            "fare": df.loc[ok, "fare_amount"].astype("float32").values,
        }
    )
    print(f"{month}: kept {len(out):,} / {n0:,} trips ({len(out) / n0:.1%})")
    return out


def main(force: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    months = sorted(p.stem.replace("yellow_tripdata_", "") for p in RAW.glob("yellow_tripdata_*.parquet"))

    zpath = OUT / "zones.parquet"
    if force or not zpath.exists():
        build_zones().to_parquet(zpath)
    zones = pd.read_parquet(zpath)
    valid = set(zones["LocationID"]) - UNKNOWN_ZONES

    # per-month shards with done markers
    for m in months:
        shard, done = OUT / f"clean_{m}.parquet", OUT / f"clean_{m}.done"
        if done.exists() and not force:
            print(f"skip {m} (done)")
            continue
        clean_month(m, valid).to_parquet(shard)
        done.write_text("ok")

    trips = pd.concat([pd.read_parquet(OUT / f"clean_{m}.parquet") for m in months], ignore_index=True)

    # demand per (date, 15-min bucket, origin, destination)
    t = trips["pickup"]
    demand = (
        pd.DataFrame(
            {
                "date": t.dt.strftime("%Y-%m-%d"),
                "bucket": (t.dt.hour * 4 + t.dt.minute // 15).astype("int16"),
                "pu": trips["pu"],
                "do": trips["do"],
            }
        )
        .groupby(["date", "bucket", "pu", "do"], observed=True)
        .size()
        .rename("n")
        .reset_index()
    )
    demand["n"] = demand["n"].astype("int32")
    demand.to_parquet(OUT / "demand.parquet")

    # travel physics from training months only
    tr = trips[trips["pickup"].dt.strftime("%Y-%m").isin(TRAIN_MONTHS)]
    od = (
        tr.groupby(["pu", "do"])
        .agg(
            duration_min=("duration_min", "median"),
            distance_mi=("distance_mi", "median"),
            fare=("fare", "median"),
            n=("fare", "size"),
        )
        .reset_index()
    )
    od.to_parquet(OUT / "od_stats.parquet")

    hour = tr["pickup"].dt.hour
    pace = tr["duration_min"] / tr["distance_mi"]
    by_hour = pace.groupby(hour).median()
    hs = (by_hour / by_hour.median()).rename("tt_multiplier").reset_index().rename(columns={"pickup": "hour"})
    hs.to_parquet(OUT / "hour_speed.parquet")

    print(f"demand rows {len(demand):,}; od pairs {len(od):,}; dates {demand['date'].nunique()}")
    (OUT / "ALL.done").write_text("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
