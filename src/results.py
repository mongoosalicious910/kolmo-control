"""The one results format: every run appends one row to a CSV under results/.

Core columns (every row has them, NaN if not applicable):
  phase, method, preset, episode_steps, penalty_type, penalty, seed,
  tke, tke_std, effort, return, sim_steps, wall_clock_s, settings
`tke`, `effort`, `return` come from evaluate.py on the 8 held-out test flows
(per-step mean TKE / tke_ref, per-step mean effort, mean episode return; tke_std is the
spread across the 8 flows). `sim_steps` counts every env step spent producing the
result (training / search), `settings` is a JSON string of anything else.
Extra columns (e.g. a1..a4 for constant actions) are allowed; the file is rewritten with
the union of columns when a new one appears.
"""

import json
import os

import pandas as pd

from src.env import ROOT

CORE = ["phase", "method", "preset", "episode_steps", "penalty_type", "penalty", "seed",
        "tke", "tke_std", "effort", "return", "sim_steps", "wall_clock_s", "settings"]


def results_path(*parts) -> str:
    return os.path.join(ROOT, "results", *parts)


def append_row(path: str, row: dict) -> None:
    row = dict(row)
    if isinstance(row.get("settings"), dict):
        row["settings"] = json.dumps(row["settings"], sort_keys=True)
    new = pd.DataFrame([row])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        old = pd.read_csv(path)
        if set(new.columns) <= set(old.columns):
            new.reindex(columns=old.columns).to_csv(path, mode="a", header=False, index=False)
            return
        new = pd.concat([old, new], ignore_index=True)
    cols = [c for c in CORE if c in new.columns] + [c for c in new.columns if c not in CORE]
    new[cols].to_csv(path, index=False)


def write_table(path: str, rows: list) -> None:
    """Write a whole diagnostic table (time series, scans) at once."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_config(path: str) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)
