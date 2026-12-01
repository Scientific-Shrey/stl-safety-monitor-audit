"""Shared helpers for the warning-time and noise extensions.
Reuses the reproduction thread's loader and STL evaluator."""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/project-files/predictive-monitoring/reproduction")
import loaders, stl  # noqa

REPO = Path("/home/claude/src/ObSTLearn")
DT = {"lead_follower": 0.010, "traffic_cones": 0.032}   # seconds per step (derived from traces)
RES = {"lead_follower": "lead-follower", "traffic_cones": "traffic-cones"}
PARTS = {"lead_follower": [("testing_main", range(1, 201)), ("testing_additional", range(201, 401))],
         "traffic_cones": [("testing_main", range(2001, 2201)), ("testing_additional", range(4201, 4401))]}


def ensembles(cs):
    d = REPO / "RESULTS" / RES[cs] / "original"
    dirs = sorted([x for x in d.iterdir() if (x / "testing.text").exists()], key=lambda x: int(x.name.split("_")[0]))
    out = []
    for ed in dirs:
        txt = ed.read_text() if False else (ed / "testing.text").read_text()
        forms = re.findall(r"Formula:\s*\n\s*(.+)", txt.split("### Average results")[0])
        out.append([stl.parse(f.strip()) for f in forms])
    return out


def full_traces(cs):
    """Untruncated traces (horizon=0) with label and first-violation index."""
    rows = []
    for sub, idx in PARTS[cs]:
        folder = REPO / "data" / cs / "final_datasets" / sub
        s, u = loaders.collect(cs, folder, idx, 0)
        for (i, tr), uns in [(x, False) for x in s] + [(x, True) for x in u]:
            if cs == "lead_follower":
                d = tr[9]; viol = (d <= 5) | (d >= 15)
                viol = (d - 5 < 0) | (15 - d < 0)
            else:
                viol = tr[14] - 0.75 < 0
            tv = int(np.argmax(viol)) if viol.any() else None
            rows.append(dict(id=i, trace=tr, unsafe=uns, tv=tv, n=tr.shape[1]))
    return rows
