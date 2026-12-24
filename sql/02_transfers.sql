-- Named view over the raw Torvik dump, then season-to-season transfer pairing.
--
-- NOTE: raw_players is loaded headerless, so columns are addressed by position.
-- If Torvik ever changes its column order this view silently reads the wrong
-- fields. scripts/load_torvik.py asserts the expected width on load.
CREATE OR REPLACE VIEW players AS
SELECT "32" AS player_id, "0" AS player, "1" AS team, "2" AS conf,
       "31" AS season, "25" AS class_yr, "64" AS role,
       "3"  AS games,
       "4"  AS min_pct,
       "5"  AS ortg,
       "6"  AS usage,
       -- carried through for richer features and alternative targets
       "7"  AS efg_pct,
       "8"  AS ts_pct,
       "9"  AS orb_pct,
       "10" AS drb_pct,
       "11" AS ast_pct,
       "12" AS to_pct,
       "20" AS three_att,
       "21" AS three_pct,
       "22" AS blk_pct,
       "23" AS stl_pct
FROM raw_players;

CREATE OR REPLACE VIEW transfers AS
WITH paired AS (
    SELECT *,
        LAG(team)      OVER w AS prev_team,
        LAG(conf)      OVER w AS prev_conf,
        LAG(season)    OVER w AS prev_season,
        LAG(role)      OVER w AS prev_role,
        LAG(games)     OVER w AS prev_games,
        LAG(min_pct)   OVER w AS prev_min_pct,
        LAG(ortg)      OVER w AS prev_ortg,
        LAG(usage)     OVER w AS prev_usage,
        LAG(efg_pct)   OVER w AS prev_efg_pct,
        LAG(ts_pct)    OVER w AS prev_ts_pct,
        LAG(orb_pct)   OVER w AS prev_orb_pct,
        LAG(drb_pct)   OVER w AS prev_drb_pct,
        LAG(ast_pct)   OVER w AS prev_ast_pct,
        LAG(to_pct)    OVER w AS prev_to_pct,
        LAG(three_att) OVER w AS prev_three_att,
        LAG(three_pct) OVER w AS prev_three_pct,
        LAG(blk_pct)   OVER w AS prev_blk_pct,
        LAG(stl_pct)   OVER w AS prev_stl_pct
    FROM players
    WINDOW w AS (PARTITION BY player_id ORDER BY season)
)
SELECT * FROM paired
WHERE prev_team IS NOT NULL
  AND team <> prev_team
  AND season = prev_season + 1;
