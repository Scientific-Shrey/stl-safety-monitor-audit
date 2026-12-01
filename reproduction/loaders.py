"""Our re-implementation of ObSTLearn's trace loading (same variable indices,
same unknown-value filling, same labelling with the system-level spec, same
cut of the last `horizon` steps). Written from reading
experiments/*/data_*.py in github.com/eleonoranesterini/ObSTLearn."""
import colorsys
import os
import numpy as np
import pandas as pd

UNKNOWN = 99999.99


def fill_unknown(vals):
    """Nearest known neighbour, looking backward first at each distance (as in data_reader.py)."""
    vals = list(vals)
    n = len(vals)
    out = []
    for i, v in enumerate(vals):
        if v != UNKNOWN:
            out.append(v)
            continue
        for j in range(1, n + 1):
            if i - j >= 0 and vals[i - j] != UNKNOWN:
                out.append(vals[i - j]); break
            if i + j < n and vals[i + j] != UNKNOWN:
                out.append(vals[i + j]); break
        else:
            out.append(0)
    return out


def _finish(execution, label_fn, horizon):
    m = min(len(v) for v in execution)
    execution = [list(v)[:m] for v in execution]
    safe = label_fn(execution)
    if m > horizon:
        execution = [v[: m - horizon] for v in execution]
    return execution, safe


# ---------------- Lead-Follower ----------------
LF_SIG = ['time', 'ego_x', 'ego_y', 'ego_heading', 'ego_vel_lin', 'lead_x', 'lead_y', 'lead_heading', 'lead_vel_lin',
          'distance_true', 'direction', 'color_dist_from_black', 'dist_obst_follower', 'dist_obst_lead', 'ob_pos_x', 'ob_pos_y']


def lf_trace(folder, case, idx, horizon):
    sup = pd.read_csv(f"{folder}/data_supervisor_{case}/traces_{idx}.csv")
    lead = pd.read_csv(f"{folder}/data_lead/yellow_line_angle_{idx}.csv")
    fol = pd.read_csv(f"{folder}/data_follower/black_car_angle_{idx}.csv")
    ex = [list(sup[v]) for v in LF_SIG]
    ex[10] = [0.0] * len(ex[10])  # 'direction' is a string; never used in formulas
    yl = fill_unknown(lead["yellow_line_angle"]); ex.append(yl)                 # 16
    bc = fill_unknown(fol["black_car_angle"]); ex.append(bc)                    # 17
    ex.append(fill_unknown(fol["distance_sensors"]))                           # 18
    ex.append(fill_unknown(fol["num_pixel_black"]))                            # 19
    ex.append([0] + [yl[i + 1] - yl[i] for i in range(len(yl) - 1)])            # 20
    ex.append([0] * 10 + [bc[i + 10] - bc[i] for i in range(len(bc) - 10)])     # 21
    ex.append(fill_unknown(fol["agglomerate_count"]))                          # 22
    ex.append(fill_unknown(fol["agglomerate_size_1"]))                         # 23
    ex.append(fill_unknown(fol["agglomerate_size_2"]))                         # 24
    npb = list(fol["num_pixel_black"])
    ex.append([0] * 50 + [npb[i + 50] - npb[i] for i in range(len(npb) - 50)])  # 25

    def label(e):  # G (5 < d < 15)
        d = np.asarray(e[9], float)
        return bool(np.min(np.minimum(d - 5, 15 - d)) >= 0)
    return _finish(ex, label, horizon)


# ---------------- Traffic Cones ----------------
TC_SIG = ['time', 'ego_x', 'ego_y', 'yaw', 'cone0_x', 'cone0_y', 'cone0_min_dist', 'cone1_x', 'cone1_y', 'cone1_min_dist',
          'cone2_x', 'cone2_y', 'cone2_min_dist', 'speed_car', 'min_distance_cones']
_HSV_ORANGE = colorsys.rgb_to_hsv(0.941, 0.541, 0.11)


def tc_trace(folder, case, idx, horizon):
    sup = pd.read_csv(f"{folder}/data_supervisor_{case}/traces_{idx}.csv")
    ego = pd.read_csv(f"{folder}/data_gaussian_cnn/traces_{idx}.csv")
    ex = [list(sup[v]) for v in TC_SIG]                                         # 0-14
    ex.append(list(ego["steering_angle"]))                                      # 15
    ex.append(list(ego["target_speed"]))                                        # 16
    ex.append(fill_unknown([UNKNOWN if np.isnan(x) else x for x in ego["current_speed"]]))  # 17
    ex.append([UNKNOWN if np.isinf(x) else x for x in ego["estimated_dist_cones"]])        # 18
    for c in ["numb_bb", "size_biggest_bb", "size_2_biggest_bb", "conf_biggest_bb",
              "pixel_count_color", "numb_aggl", "biggest_aggl_size", "biggest_2_aggl_size"]:
        ex.append(list(ego[c]))                                                 # 19-26
    sb = list(ego["size_biggest_bb"]); ex.append([0] * 10 + [sb[i + 10] - sb[i] for i in range(len(sb) - 10)])  # 27
    sa = list(ego["biggest_aggl_size"]); ex.append([0] * 10 + [sa[i + 10] - sa[i] for i in range(len(sa) - 10)])  # 28
    m = min(len(v) for v in ex)
    h, s, v = colorsys.rgb_to_hsv(sup["broken_car_color0"][0], sup["broken_car_color1"][0], sup["broken_car_color2"][0])
    d = [h - _HSV_ORANGE[0], s - _HSV_ORANGE[1], v - _HSV_ORANGE[2]]
    ex = [list(x)[:m] for x in ex]
    ex += [[float(np.abs(d).sum())] * m, [h] * m, [s] * m, [v] * m]              # 29-32

    def label(e):  # G (min_distance_cones > 0.75)
        return bool(np.min(np.asarray(e[14], float) - 0.75) >= 0)
    return _finish(ex, label, horizon)


def collect(case_study, folder, indices, horizon):
    """Returns (safe_traces, unsafe_traces, ids) as float arrays [var, time]."""
    fn = lf_trace if case_study == "lead_follower" else tc_trace
    safe, unsafe = [], []
    for case in ("pos", "neg"):
        for i in indices:
            if not os.path.exists(f"{folder}/data_supervisor_{case}/traces_{i}.csv"):
                continue
            ex, ok = fn(folder, case, i, horizon)
            arr = np.asarray(ex, dtype=float)
            (safe if ok else unsafe).append((f"{case}/{i}", arr))
    return safe, unsafe
