"""Load every training_main and test run once (untruncated) and cache them.
Each run: full trace [var, time], unsafe flag, first-violation step tv (None if safe).
Usage: python cache_data.py <case> <out.pkl>"""
import pickle, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/mnt/project-files/predictive-monitoring/reproduction")
import loaders  # noqa
from common import REPO, PARTS, violation_index

TRAIN = {"lead_follower": range(0, 2000), "traffic_cones": range(0, 2000)}


def load(args):
    cs, sub, i = args
    s, u = loaders.collect(cs, REPO / "data" / cs / "final_datasets" / sub, [i], 0)
    return [dict(id=f"{sub}/{k}", trace=t.astype(np.float32), unsafe=uns, tv=violation_index(cs, t), n=t.shape[1])
            for (k, t), uns in [(x, False) for x in s] + [(x, True) for x in u]]


if __name__ == "__main__":
    cs = sys.argv[1]
    jobs = {"train": [(cs, "training_main", i) for i in TRAIN[cs]],
            "test": [(cs, sub, i) for sub, idx in PARTS[cs] for i in idx]}
    out = {}
    with Pool(4) as p:
        for k, j in jobs.items():
            out[k] = [r for rs in p.map(load, j, chunksize=8) for r in rs]
            print(cs, k, len(out[k]), sum(r["unsafe"] for r in out[k]), flush=True)
    pickle.dump(out, open(sys.argv[2], "wb"), protocol=4)
