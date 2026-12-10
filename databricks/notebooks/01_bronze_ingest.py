# Databricks notebook source
# MAGIC %md
# MAGIC # 1 · Bronze: land raw nflverse data
# MAGIC Downloads weekly player stats (2016 → current), schedule/results, rosters, player bios, snap counts and
# MAGIC play-by-play into the `raw` volume, then writes them as Delta tables unchanged.
# MAGIC
# MAGIC Free Edition limits outbound internet. If GitHub isn't reachable, the GitHub Action uploads the same files to
# MAGIC the volume before triggering this job, and this step uses those.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from giq_pipeline import lakehouse
counts = lakehouse.ingest_bronze(spark, NS, RAW_DIR, season_=SEASON)
display(spark.createDataFrame([(k, v) for k, v in counts.items()], "table string, rows long"))
