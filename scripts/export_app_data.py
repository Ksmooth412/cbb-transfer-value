"""Rebuild app_data/transfers.csv from DuckDB.

The app ships with a flat CSV so it needs no database at runtime. This script is
the only thing that should write it, so the shipped data is always reproducible
from the SQL rather than assembled by hand.

    python scripts/load_torvik.py      # pull raw seasons
    python scripts/append_2026.py      # optional: append a manual season
    python scripts/export_app_data.py  # rebuild the app's CSV
"""
import os
import sys

import duckdb

DB = "data/cbb.duckdb"
OUT = "app_data/transfers.csv"
SQL = ("sql/02_transfers.sql", "sql/03_features.sql")


def main() -> None:
    if not os.path.exists(DB):
        sys.exit(f"{DB} not found. Run scripts/load_torvik.py first.")

    con = duckdb.connect(DB)
    for f in SQL:
        con.execute(open(f).read())
    df = con.execute("SELECT * FROM transfer_features").fetchdf()
    con.close()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"wrote {OUT}: {len(df)} rows, {len(df.columns)} columns")
    print("\nrows per season:")
    print(df.groupby("season").size().to_string())
    print(f"\nmin_pct range: {df.min_pct.min():.1f} to {df.min_pct.max():.1f}")

    # The filter that used to live in 03_features.sql cut everything below 20.
    # If the floor is still 20.0 the outcome filter is back; fail loudly.
    if df.min_pct.min() >= 19.99:
        print(
            "\nWARNING: the lowest min_pct is 20.0, which means the sample is still "
            "being filtered on the outcome. Check sql/03_features.sql.",
            file=sys.stderr,
        )
    else:
        below = (df.min_pct < 20).mean() * 100
        print(f"{below:.1f}% of rows fall below 20% minutes (previously excluded)")


if __name__ == "__main__":
    main()
