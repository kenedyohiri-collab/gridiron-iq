"""Runs the Databricks layer end to end on a local Spark session (parquet instead of Delta,
a temp folder instead of a UC Volume, a local MLflow store instead of Unity Catalog)."""
import os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Spark 3.5 + Java 21 needs these for Arrow (Databricks runtimes already set them)
os.environ["_JAVA_OPTIONS"] = (os.environ.get("_JAVA_OPTIONS", "") + " --add-opens=java.base/java.nio=ALL-UNNAMED"
                               " --add-opens=java.base/sun.nio.ch=ALL-UNNAMED -Dio.netty.tryReflectionSetAccessible=true")
from pyspark.sql import SparkSession
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
from giq_pipeline import lakehouse

tmp = tempfile.mkdtemp(prefix="giq_lh_")
raw, exp = os.path.join(tmp, "raw"), os.path.join(tmp, "exports")
shutil.copytree(os.path.join(os.path.dirname(__file__), "..", "cache"), raw)
spark = (SparkSession.builder.master("local[2]").appName("giq-test")
         .config("spark.sql.warehouse.dir", os.path.join(tmp, "wh")).config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .config("spark.driver.memory", "3g").config("spark.driver.extraJavaOptions", "--add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED -Dio.netty.tryReflectionSetAccessible=true").getOrCreate())
spark.sql("CREATE DATABASE IF NOT EXISTS giq")
# open-source Spark 3.5's Arrow toPandas() doesn't run on Java 21; read the table files directly instead
import pandas as pd
lakehouse.read = lambda spark, ns, name: pd.read_parquet(os.path.join(tmp, "wh", f"{ns}.db", name))
mlflow.set_tracking_uri("file://" + os.path.join(tmp, "mlruns"))
mlflow.set_experiment("gridiron-iq")
t = time.time()
lakehouse.ingest_bronze(spark, "giq", raw, history=list(range(2016, 2026)), fmt="parquet")
lakehouse.build_silver(spark, "giq", fmt="parquet")
m, metrics, pred, run_id = lakehouse.train_and_register(spark, "giq", registered_name="giq_ros_model", mlflow=mlflow, fmt="parquet")
D = lakehouse.build_gold(spark, "giq", raw, exp, predictions=pred, fmt="parquet")
print("tables:", [r.tableName for r in spark.sql("SHOW TABLES IN giq").collect()])
spark.sql("SELECT name, team, pos_group, ai_grade, tier, ros_per_game, trend FROM giq.gold_player_grades ORDER BY ai_grade DESC, value_score DESC LIMIT 6").show(truncate=False)
spark.sql("SELECT abbr, w, l, srs, playoff_seed FROM giq.gold_team_standings ORDER BY srs DESC LIMIT 5").show()
print("exports:", sorted(os.listdir(exp)), f"{time.time()-t:.0f}s", "run", run_id)
spark.stop()
