"""Download DOF sales + PLUTO for Manhattan from NYC Open Data (Socrata)."""
import csv
import io
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from cresignal.config import RAW, load_env

BASE = "https://data.cityofnewyork.us/resource/{id}.csv"
PAGE = 50_000

# DOF annualized sales use borough '1', PLUTO uses 'MN'
SOURCES = {
    "dof_sales": {"id": "w2pb-icbu", "where": "borough='1'", "select": None},
    "pluto": {
        "id": "64uk-42ks",
        "where": "borough='MN'",
        "select": ("bbl,borough,block,lot,bldgclass,landuse,lotarea,bldgarea,comarea,officearea,"
                   "retailarea,resarea,unitsres,unitstotal,numfloors,yearbuilt,yearalter1,"
                   "zipcode,cd,latitude,longitude,assesstot"),
    },
}


def _get(url: str, token: str | None) -> str:
    headers = {"Accept": "text/csv"}
    if token:
        headers["X-App-Token"] = token
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return r.read().decode("utf-8")
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"download failed: {e}\n{url}") from None
            time.sleep(2 ** attempt)


def fetch(name: str, out_dir: Path = RAW, token: str | None = None) -> Path:
    src = SOURCES[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.csv"
    rows, offset, writer = 0, 0, None
    with open(out, "w", newline="") as f:
        while True:
            params = {"$where": src["where"], "$limit": PAGE, "$offset": offset, "$order": ":id"}
            if src["select"]:
                params["$select"] = src["select"]
            text = _get(BASE.format(id=src["id"]) + "?" + urllib.parse.urlencode(params), token)
            reader = csv.reader(io.StringIO(text))
            header = next(reader, None)
            batch = list(reader)
            if writer is None:
                writer = csv.writer(f)
                writer.writerow(header)
            writer.writerows(batch)
            rows += len(batch)
            print(f"  {name}: {rows:,} rows")
            if len(batch) < PAGE:
                break
            offset += PAGE
    if rows == 0:
        raise RuntimeError(f"{name}: 0 rows for {src['where']}")
    return out


def fetch_all(token: str | None = None) -> None:
    for name in SOURCES:
        fetch(name, token=token)


RENT_FILES = """Two files to download by hand into data/raw/:
  streeteasy_rent.csv  https://streeteasy.com/blog/data-dashboard/  median asking rent, all apartments
                       (the site's terms don't allow automated downloads)
  treasury_10y.csv     https://fred.stlouisfed.org/series/DGS10  Download > CSV"""


if __name__ == "__main__":
    load_env()
    if "rents" in sys.argv:
        print(RENT_FILES)
    else:
        fetch_all(os.environ.get("NYC_APP_TOKEN"))
