# Databricks notebook source
# MAGIC %md
# MAGIC # 2 · Silver: clean, conformed tables
# MAGIC * `silver_player_season`: one row per player, with season totals, games and starts from snap counts, and success rates from play-by-play
# MAGIC * `silver_team_games`: one row per team-game
# MAGIC * `silver_player_week_value`: weekly production score for every player-week since 2016 (the model's training signal)

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from giq_pipeline import lakehouse
S = lakehouse.build_silver(spark, NS, season_=SEASON)
display(spark.table(f"{NS}.silver_player_season").orderBy("fantasy_points_ppr", ascending=False).limit(25))
