CREATE OR REPLACE VIEW transfer_features AS
WITH pos_players AS (
    SELECT *,
        CASE
            WHEN role IN ('Pure PG', 'Scoring PG', 'Combo G') THEN 'G'
            WHEN role IN ('Wing G', 'Wing F') THEN 'W'
            WHEN role IN ('Stretch 4', 'PF/C', 'C') THEN 'B'
            ELSE 'Other'
        END AS pos_group
    FROM players
),
returners AS (
    SELECT curr.team, curr.season, prev.pos_group, prev.min_pct AS prev_min_pct
    FROM pos_players curr
    JOIN pos_players prev
      ON curr.player_id = prev.player_id
     AND curr.team = prev.team
     AND curr.season = prev.season + 1
),
team_ret AS (
    SELECT team, season, ROUND(SUM(prev_min_pct) / 5.0, 1) AS team_ret_pct
    FROM returners
    GROUP BY 1, 2
),
pos_ret AS (
    SELECT team, season, pos_group, ROUND(SUM(prev_min_pct), 1) AS pos_ret_min
    FROM returners
    GROUP BY 1, 2, 3
),
transfers_pos AS (
    SELECT *,
        CASE
            WHEN prev_role IN ('Pure PG', 'Scoring PG', 'Combo G') THEN 'G'
            WHEN prev_role IN ('Wing G', 'Wing F') THEN 'W'
            WHEN prev_role IN ('Stretch 4', 'PF/C', 'C') THEN 'B'
            ELSE 'Other'
        END AS pos_group
    FROM transfers
    -- Require a real prior-season sample to predict FROM. This conditions on an
    -- input, which is a legitimate modelling choice.
    --
    -- Do NOT add a filter on min_pct here. min_pct is the target: filtering on it
    -- selects the sample on the outcome, deletes every transfer who did not play,
    -- and makes the model structurally unable to predict a bench role.
    WHERE prev_min_pct >= 20
)
SELECT
    t.*,
    CASE WHEN t.prev_conf IN ('ACC','B10','B12','SEC','BE','P12') THEN 2 ELSE 1 END AS prev_level,
    CASE WHEN t.conf      IN ('ACC','B10','B12','SEC','BE','P12') THEN 2 ELSE 1 END AS new_level,
    (CASE WHEN t.conf      IN ('ACC','B10','B12','SEC','BE','P12') THEN 2 ELSE 1 END)
  - (CASE WHEN t.prev_conf IN ('ACC','B10','B12','SEC','BE','P12') THEN 2 ELSE 1 END) AS level_jump,
    t.ortg - t.prev_ortg AS ortg_change,
    COALESCE(tr.team_ret_pct, 0.0) AS team_ret_pct,
    COALESCE(pr.pos_ret_min, 0.0)  AS pos_ret_min
FROM transfers_pos t
LEFT JOIN team_ret tr
  ON t.team = tr.team AND t.season = tr.season
LEFT JOIN pos_ret pr
  ON t.team = pr.team AND t.season = pr.season AND t.pos_group = pr.pos_group;
