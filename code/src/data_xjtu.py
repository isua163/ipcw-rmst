"""XJTU-SY bearing data: horizontal-RMS trajectories, operating conditions, and policy calibration.

The end point T_i is the number of acquisition records up to the published end of the test; no
physical failure threshold is inferred. Two layouts of the public data are read:

* CSV: <root>/<condition>/<Bearing_i_j>/1.csv, 2.csv, ... with columns horizontal, vertical;
* MAT: <root>/originaldata/bearing{i}.mat, one file per bearing, with the variable ``rawnet`` of
  shape (samples, channels, records).
"""
import os
import re
import glob
import numpy as np


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


# ---------- format detection ----------
def _detect_format(root):
    has_mat = has_csv = False
    for _, _, fs in os.walk(root):
        low = [f.lower() for f in fs]
        has_mat = has_mat or any(f.endswith(".mat") for f in low)
        has_csv = has_csv or any(f.endswith(".csv") for f in low)
    if has_mat:
        return "mat"
    if has_csv:
        return "csv"
    return None


def _bearing_number(path):
    m = re.search(r"(\d+)", os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else path


# ---------- CSV format (one file per acquisition) ----------
def _read_record(path):
    try:
        return np.loadtxt(path, delimiter=",")
    except ValueError:
        return np.loadtxt(path, delimiter=",", skiprows=1)


def list_bearings_csv(root):
    out = [dp for dp, _, fs in os.walk(root) if any(f.lower().endswith(".csv") for f in fs)]
    return sorted(out)


def load_hi_trajectory_csv(bearing_dir, channel=0):
    files = sorted(glob.glob(os.path.join(bearing_dir, "*.csv")), key=_bearing_number)
    return np.array([rms(_read_record(f)[:, channel]) for f in files], float)


# ---------- MAT format (one file per bearing; trajectory in a 3-D array) ----------
def _canonical3d(arr):
    """Reorder a 3-D vibration array to (samples, channels, records)."""
    shp = arr.shape
    twos = [i for i, s in enumerate(shp) if s == 2]
    ch = twos[0] if twos else int(np.argmin(shp))
    samp = int(np.argmax(shp))
    rec = ({0, 1, 2} - {ch, samp}).pop()
    return np.transpose(arr, (samp, ch, rec))


def list_bearings_mat(root):
    mats = [os.path.join(dp, f) for dp, _, fs in os.walk(root)
            for f in fs if f.lower().endswith(".mat")]
    orig = [m for m in mats if os.path.basename(os.path.dirname(m)).lower() == "originaldata"]
    return sorted(orig if orig else mats, key=_bearing_number)


def load_hi_trajectory_mat(mat_path, channel=0, var="rawnet"):
    from scipy.io import loadmat
    d = loadmat(mat_path, variable_names=[var]) if var else loadmat(mat_path)
    arr = d.get(var)
    if arr is None or getattr(arr, "ndim", 0) != 3:               # fall back: largest 3-D array
        d = loadmat(mat_path)
        cands = [v for k, v in d.items() if not k.startswith("__") and getattr(v, "ndim", 0) == 3]
        arr = max(cands, key=lambda a: a.size) if cands else None
    if arr is None:
        raise ValueError(f"{mat_path}: no 3-D trajectory array (expected '{var}').")
    canon = _canonical3d(np.asarray(arr, float))                  # (samples, channels, records)
    return np.array([rms(canon[:, channel, k]) for k in range(canon.shape[2])], float)


# ---------- unified loading ----------
def load_all_hi(root, channel=0):
    """Return the RMS trajectory of every bearing and its path relative to ``root``."""
    fmt = _detect_format(root)
    if fmt is None:
        raise FileNotFoundError(f"no .mat or .csv acquisition files found under {root}")
    lister, loader = ((list_bearings_mat, load_hi_trajectory_mat) if fmt == "mat"
                      else (list_bearings_csv, load_hi_trajectory_csv))
    sources = lister(root)
    if not sources:
        raise FileNotFoundError(f"no bearings found under {root} (format {fmt})")
    return [loader(x, channel) for x in sources], [os.path.relpath(x, root) for x in sources]


def infer_xjtu_conditions(names):
    """Infer XJTU-SY operating-condition labels from paths or canonical order.

    The CSV distribution normally embeds speed/load labels in the directory
    path.  The MAT distribution commonly exposes only bearing1--bearing15; its
    canonical ordering is five bearings per operating condition.
    """
    labels = []
    for name in names:
        text = str(name).replace("\\", "/").lower()
        match = re.search(
            r"(35(?:\.0)?hz[^/]*12kn|37\.5hz[^/]*11kn|40(?:\.0)?hz[^/]*10kn)",
            text,
        )
        labels.append(match.group(1) if match else "")
    if labels and all(labels):
        return np.asarray(labels, object)
    if len(names) == 15:
        canonical = ("35Hz_12kN", "37.5Hz_11kN", "40Hz_10kN")
        return np.asarray([canonical[i // 5] for i in range(15)], object)
    return np.asarray(["all"] * len(names), object)


def health_threshold(hi_trajs, percentile=70.0, weighting="record"):
    """Percentile of the pooled signal, weighting records or units equally."""
    if weighting == "record":
        return float(np.percentile(np.concatenate(hi_trajs), percentile))
    if weighting != "unit":
        raise ValueError("weighting must be 'record' or 'unit'")
    values = np.concatenate([np.asarray(h, float) for h in hi_trajs])
    weights = np.concatenate([
        np.full(len(h), 1.0 / (len(hi_trajs) * len(h)), float) for h in hi_trajs
    ])
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cdf = np.cumsum(weights)
    q = float(percentile) / 100.0
    return float(values[min(np.searchsorted(cdf, q, side="left"), len(values) - 1)])


def static_baseline_summary(observed_hi, n_records=1):
    """Return the mean of the first ``n_records`` records, a baseline covariate.

    ``n_records`` is a fixed, design-level window and must not depend on the
    complete failure time or the realised censoring time.
    """
    obs = np.asarray(observed_hi, dtype=float)
    n_records = int(n_records)
    if n_records < 1:
        raise ValueError("n_records must be at least one")
    if len(obs) < n_records:
        raise ValueError(
            f"baseline window requires {n_records} records but only {len(obs)} are observed"
        )
    return float(np.mean(obs[:n_records]))


def _log_pre_failure_hazard_mass(hi, beta, tau):
    """Log of sum exp(beta * (HI-tau)) over times strictly before failure.

    The overlay declares a terminal-time record to be a failure, not a censoring
    event (failure precedes censoring at the same recorded time).  Calibration
    must therefore exclude the final record.
    """
    arr = np.asarray(hi, dtype=float)
    if arr.size <= 1:
        return -np.inf
    eta = beta * (arr[:-1] - tau)
    m = float(np.max(eta))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.exp(eta - m).sum()))


def _expected_cens_fraction(hi_trajs, beta, tau, lam0):
    """Expected fraction censored strictly before the terminal failure time.

    For per-record hazards p_j = 1-exp(-lambda_j), the probability of at least
    one pre-failure replacement is 1-exp(-sum_j lambda_j).  The log-sum-exp
    implementation remains stable for concentrated terminal health signals.
    """
    if lam0 <= 0:
        return 0.0
    log_lam0 = float(np.log(lam0))
    probs = []
    for traj in hi_trajs:
        log_mass = _log_pre_failure_hazard_mass(traj, beta, tau)
        z = log_lam0 + log_mass
        if z >= np.log(745.0):
            prob = 1.0
        elif z <= -745.0 or not np.isfinite(z):
            prob = 0.0 if z < 0 else 1.0
        else:
            prob = float(-np.expm1(-np.exp(z)))
        probs.append(prob)
    return float(np.mean(probs)) if probs else np.nan


def calibrate_lambda0(hi_trajs, beta, tau, c_target, lo=1e-300, hi=1e3, iters=100):
    """Calibrate lambda0 to the event definition used by the overlay.

    Censoring is only possible before the final record.  A log-scale bisection
    permits very small baseline rates when beta concentrates nearly all hazard
    near the failure endpoint.
    """
    if not 0.0 <= c_target < 1.0:
        raise ValueError(f"c_target must be in [0,1), got {c_target}")
    if c_target == 0.0:
        return 0.0
    if not hi_trajs:
        raise ValueError("hi_trajs must be non-empty")

    max_fraction = float(np.mean([len(np.asarray(x)) > 1 for x in hi_trajs]))
    if c_target >= max_fraction:
        raise ValueError(
            f"c_target={c_target} is not attainable; maximum is {max_fraction}"
        )

    log_lo = float(np.log(lo))
    log_hi = float(np.log(hi))
    f_lo = _expected_cens_fraction(hi_trajs, beta, tau, float(np.exp(log_lo)))
    f_hi = _expected_cens_fraction(hi_trajs, beta, tau, float(np.exp(log_hi)))

    while f_lo > c_target and log_lo > -745.0:
        log_lo = max(-745.0, log_lo - 20.0)
        f_lo = _expected_cens_fraction(hi_trajs, beta, tau, float(np.exp(log_lo)))
    while f_hi < c_target and log_hi < 700.0:
        log_hi = min(700.0, log_hi + 20.0)
        f_hi = _expected_cens_fraction(hi_trajs, beta, tau, float(np.exp(log_hi)))

    if f_lo > c_target or f_hi < c_target:
        raise RuntimeError(
            "Could not bracket the requested censoring fraction: "
            f"f(lo)={f_lo}, f(hi)={f_hi}, target={c_target}"
        )

    for _ in range(iters):
        log_mid = 0.5 * (log_lo + log_hi)
        mid = float(np.exp(log_mid))
        if _expected_cens_fraction(hi_trajs, beta, tau, mid) < c_target:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return float(np.exp(0.5 * (log_lo + log_hi)))
