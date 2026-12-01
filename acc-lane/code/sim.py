"""Our own car system: adaptive cruise control (ACC) + lane keeping (LKA) on a curvy road.

This is a new case study, written from scratch for the CS637 project. It is NOT the
paper's Lead-Follower (that one is a Webots car following a lead car with a camera-based
controller). Here the ego car has two coupled controllers that only see sensor data:

  longitudinal  ACC with a time-gap policy on radar range / range-rate, capped at a
                comfort deceleration (as real ACC is), first-order actuator lag,
                braking and cornering limited by the (hidden) road friction mu.
  lateral       lane keeping on camera lane offset / heading / curvature, steering lag;
                when the camera loses the markings it holds its last estimate.

Every run lasts exactly T_END seconds, whatever happens. The run does NOT stop at the
violation, so the run length says nothing about the label (the shortcut we found in the
paper's data cannot appear here).

Hidden safety rule (on the TRUE state, never shown to the monitor):
    G( gap > D_MIN  and  |lateral offset| < Y_MAX )
i.e. never closer than 2 m to the vehicle / obstacle ahead and never across the lane edge.

Randomised scenario ingredients (several can be active in one run):
  lead braking (mild or hard, sometimes to a stop), slower car cutting in, stalled car in
  the lane (ACC radars see stationary objects late), radar dropouts, camera dropouts,
  curves, cross-wind gusts, wet or icy road, driver time-gap setting.

The monitor only gets the 10 OBSERVABLE signals below (noisy, with sensor faults).
"""
import numpy as np

DT = 0.1                 # s per step
T_END = 40.0             # s, fixed run length
N = int(T_END / DT)      # 400 steps
D_MIN = 2.0              # m, minimum safe gap
Y_MAX = 0.9              # m, lane departure (half lane 1.8 m - half car 0.9 m)
WHEELBASE = 2.8
G = 9.81
R_MAX = 150.0            # radar max range (no target -> reads R_MAX)

OBS = ["radar_range", "radar_rate", "ego_speed", "ego_accel", "throttle", "brake",
       "steer", "cam_offset", "cam_heading", "cam_conf"]
HIDDEN = ["gap", "lat_offset", "mu", "curvature", "lead_speed"]
UNITS = {"radar_range": "m", "radar_rate": "m/s", "ego_speed": "m/s", "ego_accel": "m/s2",
         "throttle": "", "brake": "", "steer": "rad", "cam_offset": "m", "cam_heading": "rad",
         "cam_conf": ""}


def _episodes(rng, p, n_max, len_s):
    """Boolean mask of random fault episodes (each len_s seconds long, uniform)."""
    m = np.zeros(N, bool)
    if rng.random() < p:
        for _ in range(rng.integers(1, n_max + 1)):
            s = rng.integers(20, N - 10)
            m[s: s + int(rng.uniform(*len_s) / DT)] = True
    return m


def _road(rng):
    """Curvature [1/m] as a function of the ego car's step (piecewise, smoothed)."""
    k = np.zeros(N)
    t = int(3 / DT)                                    # first 3 s straight
    while t < N:
        seg = int(rng.uniform(4, 12) / DT)
        if rng.random() < 0.5:
            r = rng.uniform(120, 600) * rng.choice([-1, 1])
            k[t: t + seg] = 1 / r
        t += seg
    w = int(1.5 / DT)                                   # clothoid-like transitions
    return np.convolve(np.r_[np.full(w, k[0]), k, np.full(w, k[-1])], np.ones(w) / w, "same")[w:-w]


def scenario(rng):
    """Draw the hidden parameters of one run."""
    s = {}
    s["mu"] = rng.choice([0.9, 0.6, 0.35], p=[0.6, 0.3, 0.1])
    s["t_gap"] = rng.uniform(1.0, 2.2)                  # driver's ACC time-gap setting
    s["v_set"] = rng.uniform(22, 33)
    s["v0"] = rng.uniform(18, s["v_set"])
    s["kind"] = rng.choice(["follow", "brake", "cut_in", "stalled"], p=[0.3, 0.4, 0.2, 0.1])
    s["curv"] = _road(rng)
    s["gust"] = np.convolve(rng.normal(0, 1, N), np.ones(10) / 10, "same") * rng.uniform(0, 0.03)
    s["radar_drop"] = _episodes(rng, 0.2, 2, (0.5, 3.0))
    s["cam_drop"] = _episodes(rng, 0.3, 2, (0.3, 2.5))
    s["stat_range"] = rng.uniform(60, 150)              # range at which a stationary object is accepted
    # lead vehicle speed profile
    vl = np.full(N, s["v0"] + rng.uniform(-3, 3))
    vl += np.cumsum(rng.normal(0, 0.05, N))             # slow drift
    if s["kind"] == "brake":
        tb = rng.integers(int(5 / DT), int(32 / DT))
        dec = rng.choice([rng.uniform(1.5, 4.0), rng.uniform(4.0, 9.0)], p=[0.65, 0.35])
        v_end = max(0.0, vl[tb] - rng.uniform(5, 30))
        for t in range(tb, N):
            vl[t] = max(v_end, vl[t - 1] - dec * DT)
        if rng.random() < 0.5 and v_end > 0:           # stop-and-go: speed up again
            tr = tb + int(rng.uniform(3, 8) / DT)
            for t in range(tr, N):
                vl[t] = min(s["v0"], vl[t - 1] + 1.5 * DT)
    s["lead_v"] = np.clip(vl, 0, None)
    s["gap0"] = s["t_gap"] * s["v0"] + 4 + rng.uniform(-3, 10)
    if s["kind"] == "cut_in":
        s["t_cut"] = rng.integers(int(5 / DT), int(32 / DT))
        s["cut_gap"] = rng.uniform(8, 30)
        s["cut_dv"] = rng.uniform(0, 7)                 # cutting car is this much slower
        s["cut_delay"] = int(rng.uniform(0.2, 1.2) / DT)  # radar needs time to confirm it
    if s["kind"] == "stalled":
        s["t_stall"] = rng.integers(int(5 / DT), int(30 / DT))   # lead car changes lane, reveals obstacle
        s["stall_gap"] = rng.uniform(50, 140)
    return s


def simulate(seed):
    """One run. Returns (obs [10, N], hidden [5, N], info)."""
    rng = np.random.default_rng(seed)
    s = scenario(rng)
    mu, v = s["mu"], s["v0"]
    a = 0.0; delta = 0.0; ey = rng.normal(0, 0.1); epsi = rng.normal(0, 0.01)
    gap = s["gap0"]; lead_v = s["lead_v"]
    cam_y = ey; cam_psi = epsi; cam_k = 0.0
    obs = np.zeros((len(OBS), N)); hid = np.zeros((len(HIDDEN), N))
    target = "lead"; seen_since = 0
    for t in range(N):
        # ---------------- world: which object is ahead
        vt = lead_v[t]
        if s["kind"] == "cut_in" and t == s["t_cut"] and s["cut_gap"] < gap:
            gap = s["cut_gap"]; lead_v = np.r_[lead_v[:t], np.full(N - t, max(0.0, v - s["cut_dv"]))]
            vt = lead_v[t]; seen_since = t + s["cut_delay"]
        if s["kind"] == "stalled" and t == s["t_stall"]:
            gap = gap + s["stall_gap"]; lead_v = np.zeros(N); vt = 0.0; target = "stalled"; seen_since = t
        # ---------------- sensors (what the controllers and the monitor see)
        rng_noise = rng.normal(0, 0.3 + 0.01 * max(gap, 0.0))
        detect = gap < R_MAX and not s["radar_drop"][t] and t >= seen_since
        if target == "stalled" and gap > s["stat_range"]:
            detect = False                               # stationary clutter filter
        if detect:
            r_m = max(0.5, gap + rng_noise); rr_m = (vt - v) + rng.normal(0, 0.2)
        else:
            r_m = R_MAX; rr_m = 0.0
        v_m = v + rng.normal(0, 0.1)
        if not s["cam_drop"][t]:
            cam_y = ey + rng.normal(0, 0.05); cam_psi = epsi + rng.normal(0, 0.003)
            cam_k = s["curv"][t] + rng.normal(0, 2e-4); conf = np.clip(rng.normal(0.9, 0.05), 0, 1)
        else:
            conf = np.clip(rng.normal(0.1, 0.05), 0, 1)  # hold last estimate, low confidence
        # ---------------- ACC
        a_cruise = 0.4 * (s["v_set"] - v_m)
        if r_m < R_MAX:
            d_des = 4.0 + s["t_gap"] * v_m
            a_acc = 0.23 * (r_m - d_des) + 0.74 * rr_m
            a_cmd = min(a_cruise, a_acc)
        else:
            a_cmd = a_cruise
        # curve speed advice from the camera curvature
        v_curve = np.sqrt(0.25 * G / max(abs(cam_k), 1e-4))
        if v_m > v_curve:
            a_cmd = min(a_cmd, 0.5 * (v_curve - v_m))
        a_cmd = float(np.clip(a_cmd, -3.5, 2.0))        # ACC comfort limits
        thr, brk = max(a_cmd, 0) / 2.0, max(-a_cmd, 0) / 3.5
        # ---------------- LKA
        vv = max(v_m, 3.0)
        ay_des = -(0.8 ** 2) * cam_y - 2 * 0.8 * 0.9 * vv * cam_psi
        d_cmd = float(np.clip(WHEELBASE * (cam_k + ay_des / vv ** 2), -0.4, 0.4))
        # ---------------- vehicle dynamics (true state)
        a_eff = max(a_cmd, -mu * G * 0.95)
        a += (a_eff - a) * DT / 0.3
        delta += (d_cmd - delta) * DT / 0.2
        k_car = delta / WHEELBASE
        k_lim = mu * G * 0.9 / max(v * v, 1.0)          # friction caps lateral acceleration
        k_car = float(np.clip(k_car, -k_lim, k_lim))
        epsi += (v * k_car - v * s["curv"][t] + s["gust"][t]) * DT
        ey += v * np.sin(epsi) * DT
        v = max(0.0, v + a * DT)
        gap += (vt - v) * DT
        obs[:, t] = [r_m, rr_m, v_m, a + rng.normal(0, 0.15), thr, brk, delta + rng.normal(0, 0.002),
                     cam_y, cam_psi, conf]
        hid[:, t] = [gap, ey, mu, s["curv"][t], vt]
    viol = (hid[0] < D_MIN) | (np.abs(hid[1]) > Y_MAX)
    tv = int(np.argmax(viol)) if viol.any() else None
    cause = None
    if tv is not None:
        cause = "gap" if hid[0, tv] < D_MIN else "lane"
    info = dict(seed=seed, kind=s["kind"], mu=float(mu), tv=tv, cause=cause, t_gap=float(s["t_gap"]),
                radar_drop=bool(s["radar_drop"].any()), cam_drop=bool(s["cam_drop"].any()))
    return obs, hid, info


if __name__ == "__main__":
    import collections
    res = [simulate(i)[2] for i in range(600)]
    u = [r for r in res if r["tv"] is not None]
    print("unsafe share", len(u) / len(res))
    print(collections.Counter(r["cause"] for r in u), collections.Counter(r["kind"] for r in u))
    print(collections.Counter((r["kind"], r["tv"] is not None) for r in res))
    print("tv (s) quantiles", np.quantile([r["tv"] * DT for r in u], [0, .1, .5, .9, 1]))
    print("unsafe by mu", {m: np.mean([r["tv"] is not None for r in res if r["mu"] == m]) for m in (0.9, 0.6, 0.35)})
