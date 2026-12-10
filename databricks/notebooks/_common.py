# Databricks notebook source
# Shared setup, pulled into each step with %run ./_common
import os, sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

for name, default in (("catalog", "workspace"), ("schema", "gridiron_iq"), ("season", "2026"), ("data_url", "")):
    dbutils.widgets.text(name, default)
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SEASON = int(dbutils.widgets.get("season"))
DATA_URL = dbutils.widgets.get("data_url")
NS = f"{CATALOG}.{SCHEMA}"
RAW_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/raw/nflverse"
EXPORT_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/exports"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.giq_ros_model"
os.environ["GIQ_CACHE"] = RAW_DIR
print(f"namespace {NS} · season {SEASON} · raw {RAW_DIR}")
