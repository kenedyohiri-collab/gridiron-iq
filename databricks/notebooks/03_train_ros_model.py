# Databricks notebook source
# MAGIC %md
# MAGIC # 3 · Rest-of-season model (MLflow + Unity Catalog)
# MAGIC Gradient-boosted model that predicts each player's production per game for the rest of the season from what
# MAGIC he's done so far. It trains on every (player, season, cutoff week) from 2016 on. The 2025 season is held out to
# MAGIC measure it against the naive "keep the current pace" forecast.
# MAGIC
# MAGIC Every run is tracked in MLflow and registered as `<catalog>.<schema>.giq_ros_model`. The `champion` alias moves to
# MAGIC the new version unless the current champion is clearly better.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import mlflow
from giq_pipeline import lakehouse

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/gridiron-iq-ros-model")
model, metrics, pred, run_id = lakehouse.train_and_register(spark, NS, registered_name=MODEL_NAME, mlflow=mlflow)
print(f"holdout {metrics['holdout_season']}: MAE {metrics['mae_model']:.3f} vs pace baseline {metrics['mae_baseline_to_date']:.3f}")
display(spark.createDataFrame([(g, d["mae_model"], d["mae_baseline"]) for g, d in metrics["by_group"].items()],
                              "position_group string, mae_model double, mae_pace_baseline double"))
