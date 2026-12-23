"""Every Manhattan lot as a point with its height, packed small for the web page.

Lot geometry only. Prices enter as one median per neighborhood, never per lot.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from cresignal.config import PROCESSED

GRID_ANGLE = np.radians(29)   # the avenues run about 29 degrees east of north
MIN_SALES = 10
NONE = 65535


def project(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Meters across town and up town."""
    east = (lon - lon.mean()) * 111_320 * np.cos(np.radians(lat.mean()))
    north = (lat - lat.mean()) * 110_540
    return (east * np.cos(GRID_ANGLE) - north * np.sin(GRID_ANGLE),
            east * np.sin(GRID_ANGLE) + north * np.cos(GRID_ANGLE))


def neighborhoods(lots: pd.DataFrame, sales: pd.DataFrame) -> pd.Series:
    """PLUTO has no DOF neighborhood names: take the block's name from the sales, else the closest lot's."""
    known = sales[sales["neighborhood"] != "MANHATTAN-UNKNOWN"]
    by_block = known.groupby("block")["neighborhood"].agg(lambda s: s.mode().iloc[0])
    name = lots["block"].map(by_block)
    have = name.notna()
    knn = KNeighborsClassifier(1).fit(lots.loc[have, ["x", "y"]], name[have])
    name[~have] = knn.predict(lots.loc[~have, ["x", "y"]])
    return name


def build(pluto: pd.DataFrame, sales: pd.DataFrame) -> tuple[np.ndarray, dict]:
    lots = pluto[["block", "latitude", "longitude", "numfloors"]].apply(pd.to_numeric, errors="coerce")
    lots = lots.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    lots["x"], lots["y"] = project(lots["latitude"], lots["longitude"])
    names = neighborhoods(lots, sales)

    ok = sales[sales["valuation_ok"]].groupby("neighborhood")["ppsf"].agg(["median", "size"])
    ok = ok[ok["size"] >= MIN_SALES].sort_index()
    listed = [n for n in sorted(names.unique())]
    index = {n: i for i, n in enumerate(listed)}

    lo, hi = lots[["x", "y"]].min(), lots[["x", "y"]].max()
    q = ((lots[["x", "y"]] - lo) / (hi - lo) * 65535).round().to_numpy()
    packed = np.column_stack([q, lots["numfloors"].fillna(0).clip(0, 200).round(), names.map(index)]).astype("<u2")
    meta = {"lots": len(lots), "size_m": [round(float(v)) for v in hi - lo],
            "neighborhoods": [{"name": n.title(), "median_ppsf": round(float(ok["median"][n])) if n in ok.index else None}
                              for n in listed]}
    return packed, meta


def write(packed: np.ndarray, path=PROCESSED / "city.bin") -> None:
    path.write_bytes(packed.tobytes())
