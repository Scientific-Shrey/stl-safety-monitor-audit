"""Two car subsystems of our own for the predictive-monitoring pipeline.

Both follow the same recipe as the paper's Webots scenarios:
  * a closed-loop controller runs on noisy sensors;
  * the safety property is on a HIDDEN true state the monitor never sees;
  * the simulation stops at the first violation (thermal shutdown / collision),
    so unsafe runs are shorter than safe runs, exactly like the paper's crash runs.

simulate_*(seed) -> dict(X=[n_var, n] observable signals, truth=[n] hidden signal,
                         n=length, unsafe=bool, tv=index of first violation (== n if unsafe))

1. Battery pack thermal management (EV battery, 1 s steps, up to 600 s).
   Hidden: cell CORE temperature. Unsafe: core >= 80 C (pack shuts down).
   Observed: surface thermistor (lags the core by ~1 min, noisy), coolant outlet
   temperature, pack current, pack voltage, ambient temperature, pump command, and the
   derived coolant rise (outlet minus ambient). A failing pump shows up as hot, stagnant
   coolant at the outlet while the pump is being driven hard.
   Hidden faults: coolant pump degradation (random onset and severity), occasional
   fast-charge / hill-climb load segments. The cooling controller only sees the
   surface sensor, so it reacts late.
   Fixes vs. the team's notebook: no run starts near the limit, ambient is a continuous
   random variable (it no longer encodes the scenario), and the label comes from the
   core temperature only.

2. Adaptive cruise control (ACC) following a lead vehicle (0.1 s steps, up to 60 s).
   Hidden: true bumper-to-bumper gap. Unsafe: gap < 1 m (collision) - run stops.
   Observed: radar range and range-rate (noisy, occasional dropouts), ego speed,
   ego acceleration (IMU), brake command. Hidden: road friction (max braking),
   lead-vehicle hard braking, and stationary obstacles revealed by a cut-out.
   This is the team member's idea (acceleration control relative to the vehicle in
   front or an obstacle) built as our own simulator.
"""
import numpy as np

BATTERY = dict(name="battery", vars=["surface_temp", "coolant_out", "current", "voltage", "ambient", "pump_cmd", "coolant_rise"],
               units=["C", "C", "A", "V", "C", "-", "C"], dt=1.0, H=30, AMAX=120, T=600, limit=80.0,
               truth_name="core temperature (C)")
ACC = dict(name="acc", vars=["radar_range", "range_rate", "ego_speed", "ego_accel", "brake_cmd"],
           units=["m", "m/s", "m/s", "m/s2", "-"], dt=0.1, H=10, AMAX=30, T=600, limit=1.0,
           truth_name="true gap (m)")


K_JOULE, K_COOL, P_FAULT, EMIN, P_SEVERE, K_SPEED = 40, 650, 0.45, (0.0, 0.1), 0.5, 4.0


def simulate_battery(seed, T=600):
    r = np.random.default_rng(seed)
    dt = 1.0
    amb0 = r.uniform(10, 42)
    ambient = amb0 + np.cumsum(r.normal(0, 0.02, T))
    # drive-cycle current: piecewise segments
    current = np.empty(T); t = 0
    while t < T:
        L = int(r.integers(20, 80))
        kind = r.choice(["idle", "cruise", "accel", "regen", "fastcharge"], p=[0.15, 0.45, 0.2, 0.1, 0.1])
        lvl = dict(idle=5, cruise=r.uniform(30, 70), accel=r.uniform(90, 160), regen=-r.uniform(20, 50),
                   fastcharge=-r.uniform(120, 200))[kind]
        current[t:t + L] = lvl + r.normal(0, 6, min(L, T - t)); t += L
    # hidden pump degradation fault
    eff = np.ones(T)
    fault = r.random() < P_FAULT
    if fault:
        on = int(r.integers(60, 330)); emin = r.uniform(*EMIN) if r.random() < P_SEVERE else r.uniform(0.65, 0.9); ramp = int(r.integers(10, 60))
        eff[on:] = 1 - (1 - emin) * np.clip((np.arange(T - on)) / ramp, 0, 1)
    R0 = r.uniform(0.9, 1.3)                    # pack resistance spread (ageing), hidden
    core = np.empty(T); surf = np.empty(T); cool = np.empty(T); u = np.empty(T)
    core[0] = r.uniform(amb0 + 2, max(amb0 + 3, 48)); surf[0] = core[0] - r.uniform(0.5, 2)
    soc = r.uniform(0.4, 0.95); volt = np.empty(T)
    ui = 0.2
    sens_surf = surf[0]
    n = T; tv = None
    for t in range(T):
        sens_surf = surf[t] + r.normal(0, 0.3)
        # PI-ish cooling controller on the surface sensor (target 35 C)
        e = sens_surf - 35.0
        ui = np.clip(ui + 0.002 * e, 0, 0.6)
        u[t] = np.clip(0.08 * e + ui, 0.1, 1.0)
        R = 1e-3 * R0 * np.exp(-(core[t] - 25) / 45)          # ohm-ish, falls with temperature
        q_joule = current[t] ** 2 * R * K_JOULE                     # W-ish
        flow = u[t] * eff[t]                                   # coolant flow (pump command x hidden pump health)
        g = (1 - np.exp(-2 * flow)) / (1 - np.exp(-2))
        t_in = ambient[t] - 3                                  # chiller inlet
        q_cool = K_COOL * g * (core[t] - t_in) / 30
        q_amb = 1.0 * (core[t] - ambient[t])
        # outlet temperature: fast flow -> close to inlet; stagnant coolant -> soaks up to the cell temperature
        cool[t] = t_in + (core[t] - t_in) * ((1 - np.exp(-2 * flow)) / (2 * flow) if flow > 1e-6 else 1.0)
        soc = np.clip(soc - current[t] * dt / 3600 / 60, 0.05, 1)
        volt[t] = 340 + 60 * soc - current[t] * R * 100
        if core[t] >= BATTERY["limit"]:
            n, tv = t, t; break
        if t + 1 < T:
            core[t + 1] = core[t] + dt / 900 * (q_joule - q_cool - q_amb) * K_SPEED + r.normal(0, 0.05)
            surf[t + 1] = surf[t] + dt / 60 * (core[t] - surf[t])
    sl = slice(0, n)
    X = np.vstack([surf[sl] + r.normal(0, 0.3, n), cool[sl] + r.normal(0, 0.2, n), current[sl] + r.normal(0, 2, n),
                   volt[sl] + r.normal(0, 0.5, n), ambient[sl] + r.normal(0, 0.3, n), u[sl]])
    X = np.vstack([X, X[1] - X[4]])             # derived: coolant outlet minus ambient (computed by the BMS)
    return dict(X=X, truth=core[sl], n=n, unsafe=tv is not None, tv=n if tv is not None else None, seed=seed, fault=fault)


def simulate_acc(seed, T=600):
    r = np.random.default_rng(seed)
    dt = 0.1
    mu = r.uniform(0.3, 1.0)                    # hidden road friction -> max braking mu*g
    amax_brake = mu * 9.81
    v_set = r.uniform(18, 33)
    vl = r.uniform(12, 30)                      # lead speed
    gap = r.uniform(20, 60); v = vl + r.uniform(-3, 3)
    a = 0.0; acmd = 0.0
    # lead events: hard braking or stationary obstacle revealed (lead cut-out)
    ev_t = int(r.integers(100, 500)) if r.random() < 0.8 else T + 1
    ev_kind = r.choice(["brake", "obstacle"], p=[0.7, 0.3])
    lead_dec = r.uniform(3, 9); lead_dur = r.uniform(1, 4)
    lead_acc_noise = 0.0
    out = np.zeros((5, T)); truth = np.zeros(T); n = T; tv = None
    tau = r.uniform(0.25, 0.6)                   # brake actuator lag, hidden
    th_gap = r.uniform(1.0, 1.8)                 # ACC time-gap setting
    stopped_obstacle = False
    for t in range(T):
        # lead dynamics
        if t == ev_t and ev_kind == "obstacle":
            # cut-out: a stopped car appears ahead at a shorter range
            gap = r.uniform(30, 90); vl = 0.0; stopped_obstacle = True
        if not stopped_obstacle:
            if ev_t <= t < ev_t + lead_dur / dt:
                al = -lead_dec
            else:
                lead_acc_noise = 0.95 * lead_acc_noise + r.normal(0, 0.08)
                al = lead_acc_noise
            vl = max(0.0, vl + al * dt)
        # sensors
        drop = r.random() < 0.02
        rng_meas = gap + r.normal(0, 0.3) if not drop else out[0, t - 1] if t else gap
        rr_meas = (vl - v) + r.normal(0, 0.25)
        # ACC controller: constant time-gap policy on measured signals
        desired = 4 + th_gap * v
        acmd = 0.25 * (rng_meas - desired) + 0.8 * rr_meas
        acmd = min(acmd, 0.5 * (v_set - v) + 0.2)
        acmd = float(np.clip(acmd, -6.0, 2.0))   # the ACC limits itself to 6 m/s^2 braking
        a_target = max(acmd, -amax_brake)
        a = a + dt / tau * (a_target - a)
        out[:, t] = [rng_meas, rr_meas, v + r.normal(0, 0.1), a + r.normal(0, 0.15), max(0.0, -acmd) / 6]
        truth[t] = gap
        if gap < ACC["limit"]:
            n, tv = t, t; break
        v = max(0.0, v + a * dt)
        gap += (vl - v) * dt
    return dict(X=out[:, :n], truth=truth[:n], n=n, unsafe=tv is not None, tv=n if tv is not None else None, seed=seed)


SYSTEMS = {"battery": (BATTERY, simulate_battery), "acc": (ACC, simulate_acc)}


def generate(system, n_runs, seed0):
    cfg, sim = SYSTEMS[system]
    rows = []
    for i in range(n_runs):
        d = sim(seed0 + i, cfg["T"])
        if d["unsafe"] and d["tv"] - cfg["H"] < 2 * cfg["H"]:
            continue                            # violates almost at once: nothing to predict, drop (as the paper's data has none)
        d["id"] = i
        rows.append(d)
    return rows
