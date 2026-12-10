# Databricks notebook source
# MAGIC %md
# MAGIC # 0 · Setup
# MAGIC Creates the schema, the `raw` volume (nflverse files) and the `exports` volume (data.json, dashboard, model outputs).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {NS} COMMENT 'Gridiron IQ football analytics'")
for vol in ("raw", "exports"):
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {NS}.{vol}")
os.makedirs(RAW_DIR, exist_ok=True)
display(spark.sql(f"SHOW VOLUMES IN {NS}"))
