"""City model built from processed NYC TLC tables: zones, travel times, demand.

A `City` covers one region (a borough). Only trips that start *and* end inside
the region are used, so the fleet never leaves the region.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

# Reference period used to normalise demand volume across regions (see Limitations in README).
REF_MONTHS = ("2024-03", "2024-04")
REF_HOURS = (6, 23)
FT_PER_MILE = 5280.0


@dataclass
class City:
    region: str
    zone_ids: np.ndarray  # TLC LocationIDs, index -> id
    tt: np.ndarray  # [Z, Z] occupied/empty travel time (min) at the daily median pace
    dist: np.ndarray  # [Z, Z] miles
    fare: np.ndarray  # [Z, Z] median fare ($)
    cand: np.ndarray  # [Z, N+1] candidate zones per zone (self first, then N nearest by travel time)
    hour_mult: np.ndarray  # [24] travel-time multiplier by hour of day
    demand: dict = field(repr=False)  # date -> {bucket: (pu_idx, do_idx, n)}
    demand_scale: float = 1.0  # multiplies historical counts (region-volume normalisation)
    lonlat: np.ndarray | None = None

    @property
    def n_zones(self) -> int:
        return len(self.zone_ids)

    @property
    def dates(self) -> list[str]:
        return sorted(self.demand)


def _region_mask(zones: pd.DataFrame, region: str) -> pd.Series:
    return zones["borough"].str.lower() == region.lower()


@lru_cache(maxsize=8)
def load_city(
    region: str = "Manhattan",
    n_neighbors: int = 8,
    target_rate_per_min: float = 1.5,
    min_zone_trips: int = 200,
    processed: str = str(PROCESSED),
) -> City:
    p = Path(processed)
    zones = pd.read_parquet(p / "zones.parquet")
    od = pd.read_parquet(p / "od_stats.parquet")
    demand = pd.read_parquet(p / "demand.parquet")
    hs = pd.read_parquet(p / "hour_speed.parquet").set_index("hour")["tt_multiplier"]

    rz = zones[_region_mask(zones, region)]
    ids_in_region = set(rz["LocationID"].astype(int))
    dem = demand[demand["pu"].isin(ids_in_region) & demand["do"].isin(ids_in_region)]
    # keep zones with enough intra-region pickups (drops parks / islands with ~no demand)
    counts = dem.groupby("pu")["n"].sum()
    keep = sorted(int(z) for z in counts[counts >= min_zone_trips].index)
    if len(keep) < n_neighbors + 1:
        raise ValueError(f"region {region} has only {len(keep)} usable zones")
    idx = {z: i for i, z in enumerate(keep)}
    Z = len(keep)
    rz = rz.set_index("LocationID").loc[keep]

    # straight-line centroid distance as fallback for unobserved OD pairs
    xy = rz[["x_ft", "y_ft"]].to_numpy() / FT_PER_MILE
    eucl = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    road = 1.3 * eucl  # detour factor
    odr = od[od["pu"].isin(idx) & od["do"].isin(idx) & (od["n"] >= 5)]
    pace = float((odr["duration_min"] / odr["distance_mi"]).median())  # min per mile
    base_fare = float(np.median(odr["fare"] / odr["distance_mi"].clip(lower=0.5)))

    dist = road.copy()
    tt = road * pace
    fare = np.maximum(3.0, road * base_fare)
    for r in odr.itertuples(index=False):
        i, j = idx[int(r.pu)], idx[int(r.do)]
        dist[i, j], tt[i, j], fare[i, j] = r.distance_mi, r.duration_min, r.fare
    # symmetrise travel *time* for empty repositioning (average of both directions)
    tt = 0.5 * (tt + tt.T)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(tt, np.maximum(np.diag(tt), 2.0))
    np.fill_diagonal(dist, np.maximum(np.diag(dist), 0.3))
    tt = np.maximum(tt, 1.0)

    order = np.argsort(tt + np.eye(Z) * -1e9, axis=1)  # self first
    cand = order[:, : n_neighbors + 1]

    # demand tables (all dates), as index arrays per (date, bucket)
    dem = dem[dem["pu"].isin(idx) & dem["do"].isin(idx)].copy()
    dem["pi"] = dem["pu"].map(idx).astype(np.int32)
    dem["di"] = dem["do"].map(idx).astype(np.int32)
    table: dict = {}
    for (d, b), g in dem.groupby(["date", "bucket"], sort=False):
        table.setdefault(d, {})[int(b)] = (g["pi"].to_numpy(), g["di"].to_numpy(), g["n"].to_numpy().astype(np.float64))

    # region-volume normalisation: mean intra-region trips/min on reference weekdays, 06-23h
    ref = dem[dem["date"].str[:7].isin(REF_MONTHS)]
    ref = ref[pd.to_datetime(ref["date"]).dt.day_of_week < 5]
    ref = ref[(ref["bucket"] >= REF_HOURS[0] * 4) & (ref["bucket"] < REF_HOURS[1] * 4)]
    minutes = ref["date"].nunique() * (REF_HOURS[1] - REF_HOURS[0]) * 60
    rate = ref["n"].sum() / max(minutes, 1)
    scale = target_rate_per_min / rate

    hour_mult = np.array([float(hs.get(h, 1.0)) for h in range(24)])
    return City(
        region=region,
        zone_ids=np.array(keep),
        tt=tt,
        dist=dist,
        fare=fare,
        cand=cand,
        hour_mult=hour_mult,
        demand=table,
        demand_scale=scale,
        lonlat=rz[["lon", "lat"]].to_numpy(),
    )
