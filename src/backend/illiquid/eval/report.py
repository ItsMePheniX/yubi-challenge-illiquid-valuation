"""Report helpers: hashes, environment, JSON writing and the console summary."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid.engine.outputs import level_tag

INPUT_FILES = ("bonds", "trades", "gsec_curve")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_hashes(data_dir) -> dict:
    out = {}
    for stem in INPUT_FILES:
        for ext in (".csv", ".parquet"):
            p = Path(data_dir) / f"{stem}{ext}"
            if p.exists():
                out[p.name] = sha256_file(p)
    return out


def environment() -> dict:
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "lightgbm", "pyarrow", "pydantic")},
    }


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(obj, path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable))


def format_summary(summary: pd.DataFrame, truth: pd.DataFrame | None, levels) -> str:
    tags = [level_tag(x) for x in levels]
    head = f"{'model':<6}{'bucket':<7}{'n':>7}{'MAE':>8}" + "".join(f"{'cov' + t:>8}" for t in tags)
    head += f"{'aci' + tags[len(tags) // 2]:>8}{'width' + tags[len(tags) // 2]:>10}"
    if truth is not None:
        head += f"{'MAEtrue':>9}"
    lines = [head]
    mid = tags[len(tags) // 2]
    tmap = {} if truth is None else truth.set_index(["model", "bucket"])["mae_truth"].to_dict()
    for r in summary.itertuples(index=False):
        d = r._asdict()
        line = f"{d['model']:<6}{d['bucket']:<7}{d['n']:>7}{d['mae']:>8.1f}" + "".join(f"{d['cov_' + t]:>8.3f}" for t in tags)
        line += f"{d.get('aci_cov_' + mid, float('nan')):>8.3f}{d['width_' + mid]:>10.1f}"
        if truth is not None:
            line += f"{tmap.get((d['model'], d['bucket']), float('nan')):>9.1f}"
        lines.append(line)
    return "\n".join(lines)
