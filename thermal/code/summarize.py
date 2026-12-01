import json, sys, glob
from pathlib import Path
import numpy as np
keys=[("paper_f1","theta0"),("fair_f1","tuned"),("fair_auc","tuned"),("online_f1","tuned"),("online_auc","tuned"),("safe_any_alarm","tuned"),("caught_h_early","tuned"),("alarm_on_at_crash","tuned"),("warn_s_median","tuned"),("sustained_s_median","tuned"),("safe_any_alarm","theta0"),("online_f1","theta0")]
for s in ("battery","acc"):
    print("==",s)
    for p in sorted(glob.glob(f"out/{s}/part_*.json")):
        d=json.load(open(p)); name=Path(p).stem[5:]
        row=[]
        for k,m in keys:
            v=np.array([e["noise0.0"][m][k] for e in d["results"]]); row.append(f"{k[:12]}/{m[:2]} {v.mean():.2f}±{v.std():.2f}")
        print(f"{name:15s}", " | ".join(row))
        nz=[]
        for l in ("0.2","0.5","1.0"):
            v=np.array([e[f"noise{l}"]["tuned"]["online_f1"] for e in d["results"]]); a=np.array([e[f"noise{l}"]["tuned"]["online_auc"] for e in d["results"]]); fa=np.array([e[f"noise{l}"]["tuned"]["safe_any_alarm"] for e in d["results"]])
            nz.append(f"n{l}: F1 {v.mean():.2f} AUC {a.mean():.2f} FA {fa.mean():.2f}")
        print(" "*16, " | ".join(nz))
