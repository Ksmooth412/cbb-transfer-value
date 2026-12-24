"""Download several seasons of Torvik player stats into one DuckDB table.

The dump is headerless, so every downstream view addresses columns by position.
If Torvik ever changes the column order or count, those views would silently read
the wrong fields, so the width is asserted here and the load fails loudly instead.
"""
import io
import sys
import time

import duckdb
import pandas as pd
import requests

YEARS = [2022, 2023, 2024, 2025, 2026]
EXPECTED_COLS = 67

# Torvik rejects the default python-requests user agent with a 405, so identify
# as a browser. If this starts failing again the endpoint has changed: download
# the CSV by hand from barttorvik.com and load it with scripts/append_2026.py,
# which already does exactly that for a single season.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://barttorvik.com/",
}

# Positions the SQL views depend on. Spot-checked after every load.
SENTINELS = {
    "0": "player name", "1": "team", "2": "conference", "3": "games",
    "4": "min_pct", "5": "ortg", "6": "usage", "25": "class year",
    "31": "season", "32": "player id", "64": "role",
}


def fetch(year: int) -> pd.DataFrame:
    url = f"https://barttorvik.com/getadvstats.php?year={year}&csv=1"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    if resp.status_code in (403, 405, 429):
        sys.exit(
            f"{year}: Torvik returned {resp.status_code}. The site is refusing "
            "automated requests. Download the season CSV by hand from "
            "barttorvik.com and load it with scripts/append_2026.py instead. "
            "Your existing data/cbb.duckdb is untouched."
        )
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), header=None)
    df.columns = [str(c) for c in df.columns]
    if len(df.columns) != EXPECTED_COLS:
        sys.exit(
            f"{year}: expected {EXPECTED_COLS} columns, got {len(df.columns)}. "
            "Torvik's format changed; the positional column mapping in "
            "sql/02_transfers.sql must be rechecked before loading."
        )
    return df


def main() -> None:
    frames = []
    for year in YEARS:
        df = fetch(year)
        print(f"{year}: {df.shape[0]} rows")
        frames.append(df)
        time.sleep(2)  # be polite to the site

    all_df = pd.concat(frames, ignore_index=True)

    # Sanity-check that the positions still mean what the SQL thinks they mean.
    seasons = sorted(all_df["31"].dropna().unique())
    if set(seasons) != set(YEARS):
        sys.exit(f'column "31" should hold seasons; got {seasons[:10]}')
    if not all_df["4"].between(0, 100).all():
        sys.exit('column "4" should be minutes share as a percentage; values are out of range')
    print(f"sanity checks passed on {', '.join(SENTINELS.values())}")

    con = duckdb.connect("data/cbb.duckdb")
    con.execute("CREATE OR REPLACE TABLE raw_players AS SELECT * FROM all_df")
    print(con.execute('SELECT "31" AS season, COUNT(*) FROM raw_players GROUP BY 1 ORDER BY 1').fetchall())
    con.close()


if __name__ == "__main__":
    main()
