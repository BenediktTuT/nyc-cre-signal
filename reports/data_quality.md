# Data quality, Manhattan sales (as of 2025-12-31)

| check | rows | action |
|---|---:|---|
| raw rows | 185,836 |  |
| exact duplicates | 1,186 | dropped |
| bad sale_date | 0 | dropped |
| missing/malformed bbl | 4,866 | rebuilt from borough+block+lot |
| price <= $10,000 | 39,449 | excluded |
| no gross sqft | 160,187 | no $/sqft |
| portfolio sale | 13,442 | excluded |
| condo unit with sqft | 5,284 | excluded |
| under $100/sqft | 1,702 | excluded |
| $/sqft outside p1-p99 of asset class | 139 | excluded |
| usable for $/sqft | 6,687 | 3.6% of rows |

## PLUTO

| check | rows | action |
|---|---:|---|
| PLUTO lots | 42,550 |  |
| PLUTO bad bbl | 0 | dropped |
| not in PLUTO | 8,417 | kept |
|   condo unit lots | 7,312 |  |
| usable rows matched to PLUTO | 6,382 | 95.4% |
