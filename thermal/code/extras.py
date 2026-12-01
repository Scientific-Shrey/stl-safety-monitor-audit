"""Two hand-made reference monitors per system (thresholds chosen on training runs, test runs untouched):
  expert : one hand-written rule an engineer would write
           battery: H[10](pump_cmd > 0.8 and coolant_rise > c)   "pump driven hard, coolant still hot"
           acc    : H[3](time-to-collision < c), TTC = radar_range / closing speed
  hidden : a threshold on the HIDDEN state (core temperature / true gap) - what you could do with a perfect sensor.
Writes out/<system>/extras.json"""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import stlmon as M
import systems


def expert(system, X):
    if system == "battery":
        s = np.where(X[5] > 0.8, X[6], 0.0)          # coolant rise, counted only while the pump is driven hard
        return -M._causal(s, 10, "min")               # low = alarm
    closing = np.maximum(-X[1], 1e-3)
    ttc = np.minimum(X[0] / closing, 30.0)
    return M._causal(ttc, 3, "max")


for system in ("battery", "acc"):
    cfg = systems.SYSTEMS[system][0]; H, dt = cfg["H"], cfg["dt"]
    out = Path(__file__).parent / "out" / system
    train, test = pickle.load(open(out / "data.pkl", "rb"))
    res = {}
    for name, fn in [("expert", lambda r: (np.arange(1, r["n"] + 1), expert(system, r["X"]))),
                     ("hidden", lambda r: (np.arange(1, r["n"] + 1),
                                           (100 - r["truth"]) if system == "battery" else r["truth"]))]:
        th = M.best_theta(M.scores(train[::2], [fn(r) for r in train[::2]], H))
        res[name] = M.metrics(test, [fn(r) for r in test], H, dt, *th)
        print(system, name, {k: round(v, 3) for k, v in res[name].items()})
    (out / "extras.json").write_text(json.dumps(res, indent=1))
