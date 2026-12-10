# Databricks notebook source
# MAGIC %md
# MAGIC # 4 · Gold tables + dashboard export
# MAGIC Runs the same build the GitHub Action runs, against the lakehouse copy of the data with the model's predictions,
# MAGIC then publishes:
# MAGIC * `gold_player_grades`: AI grade, tier, position rank, model ROS projection and trend for every player
# MAGIC * `gold_team_standings` and `gold_team_power`: records, SRS (overall / offense / defense), SOS, seeds, projected wins
# MAGIC * `/Volumes/<catalog>/<schema>/exports/`: `data.json`, `model_outputs.json` and `Gridiron_IQ_Dashboard.html`

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from giq_pipeline import lakehouse
D = lakehouse.build_gold(spark, NS, RAW_DIR, EXPORT_DIR, season_=SEASON, data_url=DATA_URL)
display(spark.sql(f"""SELECT name, team, pos_group, ai_grade, tier, pos_rank, ros_per_game, trend
                      FROM {NS}.gold_player_grades ORDER BY ai_grade DESC, value_score DESC LIMIT 50"""))
