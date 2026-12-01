"""Shared constants for the improvement experiments."""
from pathlib import Path
import numpy as np

REPO = Path("/home/claude/src/ObSTLearn")
H = 100                                                   # prediction horizon (steps), as in the paper
DT = {"lead_follower": 0.010, "traffic_cones": 0.032}     # seconds per step
NAME = {"lead_follower": "Lead-Follower", "traffic_cones": "Traffic Cones"}
PARTS = {"lead_follower": [("testing_main", range(1, 201)), ("testing_additional", range(201, 401))],
         "traffic_cones": [("testing_main", range(2001, 2201)), ("testing_additional", range(4201, 4401))]}
# the 10 observable signals the paper's grammar may use (from the authors' scripts)
VARS = {"traffic_cones": [15, 19, 20, 21, 23, 24, 25, 27, 28, 17],
        "lead_follower": [3, 4, 17, 18, 19, 21, 22, 23, 24, 25]}


def violation_index(cs, tr):
    if cs == "lead_follower":
        d = tr[9]; viol = (d - 5 < 0) | (15 - d < 0)
    else:
        viol = tr[14] - 0.75 < 0
    return int(np.argmax(viol)) if viol.any() else None
