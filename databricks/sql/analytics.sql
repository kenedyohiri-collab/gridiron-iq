-- Gridiron IQ · example queries for Databricks SQL / AI/BI dashboards
-- (replace workspace.gridiron_iq with your catalog.schema if you changed them)

-- Top 10 graded players at each position
SELECT * FROM (
  SELECT pos_group, name, team, ai_grade, tier, pos_rank, ros_per_game,
         ROW_NUMBER() OVER (PARTITION BY pos_group ORDER BY ai_grade DESC, value_score DESC) AS rn
  FROM workspace.gridiron_iq.gold_player_grades WHERE g >= 3)
WHERE rn <= 10 ORDER BY pos_group, rn;

-- Buy-low / sell-high: biggest gaps between the model's rest-of-season forecast and season-to-date production
SELECT name, team, pos_group, to_date_per_game, ros_per_game,
       ROUND(ros_per_game - to_date_per_game, 2) AS expected_change
FROM workspace.gridiron_iq.gold_player_grades
WHERE g >= 4 AND to_date_per_game > 8
ORDER BY expected_change DESC;

-- Power ratings vs record: who is better (or worse) than their win total says
SELECT abbr, w, l, srs, osrs, dsrs, sos, playoff_seed,
       ROUND(srs - (w - l) * 1.5, 1) AS luck_adjusted_gap
FROM workspace.gridiron_iq.gold_team_standings ORDER BY srs DESC;

-- Weekly production trend for one player
SELECT season, week, value
FROM workspace.gridiron_iq.silver_player_week_value
WHERE player_display_name = 'Jaxon Smith-Njigba' AND season = 2026 ORDER BY week;
