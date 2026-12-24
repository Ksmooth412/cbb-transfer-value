# Appends a manually downloaded 2026 Torvik CSV into the DuckDB raw_players table.
import pandas as pd
import duckdb

df = pd.read_csv("data/torvik_2026.csv", header=None).iloc[:, :67]
df.columns = [str(c) for c in range(67)]

con = duckdb.connect("data/cbb.duckdb")
con.execute('DELETE FROM raw_players WHERE "31" = 2026')
con.execute("INSERT INTO raw_players SELECT * FROM df")
print(con.execute('SELECT "31" AS season, COUNT(*) FROM raw_players GROUP BY 1 ORDER BY 1').fetchall())
con.close()
