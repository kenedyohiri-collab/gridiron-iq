import argparse
import json
import os

from . import build
from .config import HISTORY_SEASONS, SEASON


def main():
    ap = argparse.ArgumentParser(prog="python -m giq_pipeline", description="Gridiron IQ data pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="refresh data.json (and the single-file dashboard)")
    b.add_argument("--season", type=int, default=SEASON)
    b.add_argument("--base", help="dataset to update (default: dist/data.json, else the seed)")
    b.add_argument("--out", help="output folder (default: dist/)")
    b.add_argument("--model-outputs", help="JSON of ROS predictions (e.g. exported by the Databricks job)")
    b.add_argument("--train-model", action="store_true", help="train the ROS model locally instead")
    b.add_argument("--local-dir", help="folder of pre-downloaded nflverse parquet files")
    b.add_argument("--no-embed", action="store_true", help="skip writing the single-file dashboard")
    t = sub.add_parser("train", help="train the ROS model and write model_outputs.json")
    t.add_argument("--out", default=os.path.join(build.ROOT, "dist", "model_outputs.json"))
    t.add_argument("--local-dir")
    a = ap.parse_args()
    if a.cmd == "build":
        build.run(base_path=a.base, out_dir=a.out, season=a.season, model_outputs=a.model_outputs,
                  train_model=a.train_model, local_dir=a.local_dir, embed=not a.no_embed)
    else:
        from . import model, sources
        hist = sources.load_history(HISTORY_SEASONS, local_dir=a.local_dir)
        cur = sources.load("weekly", SEASON, local_dir=a.local_dir)
        m, metrics, params = model.train(hist)
        pred = model.predict_current(m, cur)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"meta": {"source": "local", **metrics}, "players": pred.to_dict("records")}, f)
        print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
