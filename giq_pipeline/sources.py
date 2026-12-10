"""Download nflverse parquet files with a small on-disk cache."""
import os
import time
import urllib.request

import pandas as pd

from .config import SOURCES

CACHE = os.environ.get("GIQ_CACHE", os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache"))
MAX_AGE = int(os.environ.get("GIQ_CACHE_MAX_AGE", 3 * 3600))  # seconds before a current-season file is refetched


def _path(kind, season):
    return os.path.join(CACHE, f"{kind}_{season or 'all'}.parquet")


def fetch(kind, season=None, refresh=False, max_age=MAX_AGE, local_dir=None):
    """Return a local parquet path for an nflverse file, downloading if stale.

    local_dir: optional folder of pre-downloaded files (used by Databricks when
    the workspace cannot reach GitHub; the GitHub Action uploads them there).
    """
    if local_dir:
        p = os.path.join(local_dir, os.path.basename(_path(kind, season)))
        if os.path.exists(p):
            return p
    os.makedirs(CACHE, exist_ok=True)
    p = _path(kind, season)
    fresh = os.path.exists(p) and (time.time() - os.path.getmtime(p) < max_age)
    if fresh and not refresh:
        return p
    url = SOURCES[kind].format(season=season)
    tmp = p + ".part"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gridiron-iq-pipeline"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, p)
            return p
        except Exception:
            if attempt == 2:
                if os.path.exists(p):  # stale copy beats nothing
                    return p
                raise
            time.sleep(2 * (attempt + 1))


def load(kind, season=None, columns=None, **kw):
    return pd.read_parquet(fetch(kind, season, **kw), columns=columns)


def load_history(seasons, **kw):
    """Weekly player stats for past seasons (cached for a week: they don't change)."""
    frames = []
    for s in seasons:
        try:
            frames.append(load("weekly", s, max_age=7 * 86400, **kw))
        except Exception as e:  # a missing year shouldn't stop the run
            print(f"  ! weekly {s}: {e}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
