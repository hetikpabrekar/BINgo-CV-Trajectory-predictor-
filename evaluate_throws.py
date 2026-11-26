"""
BINgo - evaluate logged throws (roadmap step 8)

Reads the CSV written by live_tracker_split.py and answers: how early, and how accurately, did we
know where each throw would land?

  * For every throw, the real landing point is taken from --landings (tape-measured, best) or,
    if not given, estimated IN HINDSIGHT from the last measured points of the flight (a proxy:
    good to a few cm, but it is not independent of the tracker).
  * For lead times 0.5 .. 0.1 s before landing, the prediction made at that moment is compared with
    the landing point. Target for catching: median error <= 10-15 cm at 0.3 s lead.
  * --sweep-drag re-predicts every frame from the logged filter state with different air-drag
    constants k and tells you which k lands closest. A crumpled paper ball is light: expect
    k around 0.05-0.25 (1/m). Use the best value as  --drag-k  in the live tracker.

Usage
    python3 evaluate_throws.py track_log.csv
    python3 evaluate_throws.py track_log.csv --sweep-drag
    python3 evaluate_throws.py track_log.csv --landings landings.csv     # columns: throw_id,x_cm,y_cm
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bingo_tracking as bt

LEADS = (0.5, 0.4, 0.3, 0.2, 0.1)
LEAD_TOL = 0.05
HINDSIGHT_SAMPLES = 8
BALL_R = 0.033


def load_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("The log is empty.")
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = float("nan") if v in ("", None) else v
        out.append(d)
    return out


def split_throws(rows):
    throws = {}
    for r in rows:
        tid = int(r["throw_id"])
        if tid > 0:
            throws.setdefault(tid, []).append(r)
    return throws


def hindsight_landing(rows, k):
    """Land position/time from the last measured points of the throw. -> (x, y, t_abs) or None"""
    acc = [r for r in rows if r["accepted"] == 1 and not np.isnan(r["X"])]
    acc = [r for r in acc if r["H"] > 0.05]
    if len(acc) < 5:
        return None
    a = acc[-HINDSIGHT_SAMPLES:]
    ts = np.array([r["t"] for r in a])
    P = np.array([[r["X"], r["Y"], r["H"]] for r in a])
    p0, v0, _ = bt.ballistic_ls_fit(ts, P)
    out = bt.landing_from_state(p0, v0, k, BALL_R)
    if out is None:
        return None
    return out["x"], out["y"], float(ts[-1] + out["t_land"])


def predictions(rows, k_resweep=None):
    """list of (t, x, y, source) for rows with a prediction. k_resweep recomputes KF predictions
    from the logged state with drag k."""
    kf, ls = [], []
    for r in rows:
        if not np.isnan(r["kf_X"]) and not np.isnan(r["kf_land_X"]):
            if k_resweep is None:
                kf.append((r["t"], r["kf_land_X"], r["kf_land_Y"]))
            else:
                o = bt.landing_from_state([r["kf_X"], r["kf_Y"], r["kf_H"]],
                                          [r["kf_vX"], r["kf_vY"], r["kf_vH"]], k_resweep, BALL_R)
                if o is not None:
                    kf.append((r["t"], o["x"], o["y"]))
        if not np.isnan(r["ls_land_X"]):
            ls.append((r["t"], r["ls_land_X"], r["ls_land_Y"]))
    return kf, ls


def error_at_leads(pred, truth_xy, t_land, leads=LEADS):
    out = {}
    if not pred:
        return out
    t = np.array([p[0] for p in pred])
    for lead in leads:
        j = int(np.argmin(np.abs((t_land - t) - lead)))
        if abs((t_land - t[j]) - lead) <= LEAD_TOL:
            out[lead] = float(np.hypot(pred[j][1] - truth_xy[0], pred[j][2] - truth_xy[1]) * 100.0)
    return out


def read_landings(path):
    d = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d[int(r["throw_id"])] = (float(r["x_cm"]) / 100.0, float(r["y_cm"]) / 100.0)
    return d


def evaluate(throws, k, manual=None, resweep=None):
    """-> per-throw list of dicts"""
    res = []
    for tid, rows in sorted(throws.items()):
        hs = hindsight_landing(rows, k)
        if hs is None:
            continue
        if manual and tid in manual:
            truth, src = manual[tid], "tape"
        else:
            truth, src = (hs[0], hs[1]), "hindsight"
        t_land = hs[2]
        kf, ls = predictions(rows, resweep)
        e_kf = error_at_leads(kf, truth, t_land)
        e_ls = error_at_leads(ls, truth, t_land)
        first_lead = (t_land - kf[0][0]) if kf else float("nan")
        acc = [r for r in rows if r["accepted"] == 1]
        H = [r["H"] for r in acc if not np.isnan(r["H"])]
        sp = [np.hypot(np.hypot(r["kf_vX"], r["kf_vY"]), r["kf_vH"]) for r in rows if not np.isnan(r["kf_vX"])]
        res.append(dict(id=tid, n=len(acc), dur=rows[-1]["t"] - rows[0]["t"], peak=max(H) if H else float("nan"),
                        speed=max(sp) if sp else float("nan"), truth=truth, src=src, t_land=t_land,
                        e_kf=e_kf, e_ls=e_ls, first_lead=first_lead,
                        g=float(np.nanmedian([r["g_est"] for r in rows])) if any(not np.isnan(r["g_est"]) for r in rows) else float("nan")))
    return res


def summarize_leads(res, key):
    rows = []
    for lead in LEADS:
        e = [r[key][lead] for r in res if lead in r[key]]
        rows.append((lead, len(e), float(np.median(e)) if e else float("nan"),
                     float(np.mean(e)) if e else float("nan"),
                     float(np.percentile(e, 90)) if e else float("nan"),
                     float(np.max(e)) if e else float("nan")))
    return rows


def print_report(res, k):
    print(f"\n{len(res)} throws evaluated (drag k used by the tracker/hindsight: {k})")
    print("\n id  samples  flight(s)  peak H(m)  speed(m/s)  truth      landing (x,y) cm      first pred lead(s)  g_est  | err@0.3s KF / LS (cm)")
    for r in res:
        e3, l3 = r["e_kf"].get(0.3, float("nan")), r["e_ls"].get(0.3, float("nan"))
        print(f" {r['id']:3d}  {r['n']:5d}   {r['dur']:7.2f}   {r['peak']:7.2f}   {r['speed']:8.1f}   {r['src']:9s} "
              f"({r['truth'][0]*100:6.1f},{r['truth'][1]*100:6.1f})     {r['first_lead']:8.2f}       {r['g']:5.1f}  | {e3:6.1f} / {l3:6.1f}")
    for name, key in (("Filter-state prediction (KF)", "e_kf"), ("Least-squares cross-check (LS)", "e_ls")):
        print(f"\n{name}: horizontal landing error vs lead time (cm)")
        print("  lead(s)   n   median   mean   90th pct   worst")
        for lead, n, med, mean, p90, mx in summarize_leads(res, key):
            print(f"   {lead:.1f}    {n:3d}  {med:6.1f}  {mean:6.1f}  {p90:8.1f}  {mx:6.1f}")
    kf3 = [r["e_kf"][0.3] for r in res if 0.3 in r["e_kf"]]
    fl = [r["first_lead"] for r in res if not np.isnan(r["first_lead"])]
    print("\n=================== RESULT ===================")
    if fl:
        print(f"Earliest usable prediction came {np.median(fl):.2f} s before landing (median).")
    if kf3:
        med = float(np.median(kf3))
        verdict = ("GOOD: within the 10-15 cm target at 0.3 s lead." if med <= 12 else
                   "BORDERLINE: 12-20 cm at 0.3 s lead; the robot needs a wide catch tolerance or better drag/timing." if med <= 20 else
                   "NOT YET: >20 cm at 0.3 s lead. Check calibration (known-point test), timing offset, and drag k first.")
        print(f"Median landing error at 0.3 s lead: {med:.1f} cm.  {verdict}")
    else:
        print("No predictions with 0.3 s lead were available (throws too short, ball lost, or too few samples).")
    srcs = {r["src"] for r in res}
    if srcs == {"hindsight"}:
        print("NOTE: the 'truth' here is a hindsight estimate from the same camera data, so these errors are "
              "OPTIMISTIC (in my simulation hindsight said 0.5 cm where the real error was 3 cm). It cannot reveal "
              "an error common to the whole system (a scale error, a tilted floor). Mark the landing spot of at "
              "least 5-10 throws with a tape and pass --landings for the honest number.")
    gs = [r["g"] for r in res if not np.isnan(r["g"])]
    if gs:
        g = float(np.median(gs))
        note = "" if 8.0 <= g <= 11.5 else "  <- far from 9.8: bad timing/scale, or strong drag in the fit"
        print(f"Free-gravity fit (median): {g:.1f} m/s^2{note}")
    print("==============================================")



def _acc(v, k):
    sp = float(np.linalg.norm(v))
    return np.array([0.0, 0.0, -bt.G]) - k * sp * v


def simulate_at(p0, v0, k, ts, h_step=0.01):
    """Positions at the (increasing, relative) times ts from state (p0, v0), drag constant k."""
    x, v, t, out = np.array(p0, float), np.array(v0, float), 0.0, []
    for tt in ts:
        while t < tt - 1e-9:
            h = min(h_step, tt - t)
            vm = v + 0.5 * h * _acc(v, k)
            x = x + h * vm
            v = v + h * _acc(vm, k)
            t += h
        out.append(x.copy())
    return np.array(out)


def drag_profile(throws, ks):
    """For each k: fit every throw's flight (raw measured points) with its own launch state and a
    SHARED drag k; return total squared error. Needs scipy (installed with ultralytics)."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return None
    data = []
    for tid, rows in sorted(throws.items()):
        a = [r for r in rows if r["accepted"] == 1 and not np.isnan(r["X"]) and r["H"] > 0.06]
        if len(a) < 6:
            continue
        ts = np.array([r["t"] for r in a]) - a[0]["t"]
        P = np.array([[r["X"], r["Y"], r["H"]] for r in a])
        p0, v0, _ = bt.ballistic_ls_fit(ts, P, t_ref=0.0)
        data.append((ts, P, np.concatenate([p0, v0])))
    if not data:
        return None
    sse = []
    for k in ks:
        tot = 0.0
        for ts, P, x0 in data:
            fun = lambda x: (simulate_at(x[:3], x[3:], k, ts) - P).ravel()
            tot += 2.0 * least_squares(fun, x0, method="lm", max_nfev=60).cost
        sse.append(tot)
    npts = sum(len(d[0]) for d in data)
    dof = max(3 * npts - 6 * len(data) - 1, 1)
    return np.array(sse), npts, len(data), dof


def drag_report(throws, ks):
    out = drag_profile(throws, ks)
    if out is None:
        print("\n(drag fit from raw points skipped: scipy missing or too few throws)")
        return None
    sse, npts, nthr, dof = out
    j = int(np.argmin(sse))
    sigma2 = sse[j] / dof
    rms_cm = 100 * np.sqrt(sse[j] / (3 * npts))
    print(f"\nDrag fit from the raw measured flights ({nthr} throws, {npts} points); residual RMS at best k: {rms_cm:.1f} cm")
    print("    k     total squared error (cm^2)")
    for k, e in zip(ks, sse):
        print(f"  {k:5.2f}   {e*1e4:10.1f}" + ("   <- best" if k == ks[j] else ""))
    if 0 < j < len(ks) - 1:
        a, b, c = np.polyfit(ks[j - 1:j + 2], sse[j - 1:j + 2], 2)
        k_best = float(-b / (2 * a)) if a > 0 else float(ks[j])
        sig_k = float(np.sqrt(sigma2 / a)) if a > 0 else float("nan")
    else:
        k_best, sig_k = float(ks[j]), float("nan")
    gain = (sse[0] - sse[j]) / max(sigma2, 1e-12)
    print(f"\nBest drag constant k = {k_best:.3f} 1/m" + (f" +- {sig_k:.3f}" if np.isfinite(sig_k) else "")
          + f"   (improvement over no drag: {gain:.0f} noise-units; >9 is significant)")
    if gain < 9:
        print("The data cannot tell drag from no drag yet (throws too slow/short, or too few). Keep k = 0, "
              "or collect more and faster throws.")
        return 0.0
    if j in (0, len(ks) - 1):
        print("The best k is at the edge of the searched range: treat it as unreliable.")
    return k_best


def sweep_drag(throws, manual, ks):
    print("\nDrag sweep: mean landing error (cm) from the logged filter state")
    print("    k     lead 0.4   lead 0.3   lead 0.2   (mean of the three)")
    best = None
    for k in ks:
        res = evaluate(throws, k, manual, resweep=k)
        row = []
        for lead in (0.4, 0.3, 0.2):
            e = [r["e_kf"][lead] for r in res if lead in r["e_kf"]]
            row.append(float(np.mean(e)) if e else float("nan"))
        m = float(np.nanmean(row)) if not all(np.isnan(row)) else float("nan")
        print(f"  {k:5.2f}   {row[0]:8.1f}   {row[1]:8.1f}   {row[2]:8.1f}   {m:8.1f}")
        if not np.isnan(m) and (best is None or m < best[1]):
            best = (k, m)
    if best:
        print(f"\nLowest landing error in this table: k = {best[0]:.2f} 1/m (mean error {best[1]:.1f} cm). "
              "This curve is flat and biased by the filter's own lag; prefer the raw-point fit above.")
        if manual is None:
            print("Caution: with hindsight truth the sweep is biased toward the k used to build the hindsight "
                  "estimate. It is trustworthy mainly with --landings (tape-measured).")
    return best


def save_plot(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lead_i, lead in enumerate(LEADS):
        e = [r["e_kf"][lead] for r in res if lead in r["e_kf"]]
        ax.scatter([lead] * len(e), e, alpha=0.5, c="tab:blue")
    med = [(l, np.median([r["e_kf"][l] for r in res if l in r["e_kf"]])) for l in LEADS
           if any(l in r["e_kf"] for r in res)]
    if med:
        ax.plot([m[0] for m in med], [m[1] for m in med], "k-o", label="median")
    ax.axhline(12, color="r", ls="--", label="target ~12 cm")
    ax.invert_xaxis()
    ax.set_xlabel("lead time before landing (s)"); ax.set_ylabel("landing error (cm)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"Saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--landings", default=None, help="CSV with columns throw_id,x_cm,y_cm (tape-measured)")
    ap.add_argument("--drag-k", type=float, default=0.0, help="the k the tracker used (for hindsight truth)")
    ap.add_argument("--sweep-drag", action="store_true")
    ap.add_argument("--plot", default="throw_errors.png")
    args = ap.parse_args()

    rows = load_rows(args.log)
    throws = split_throws(rows)
    if not throws:
        raise SystemExit("No confirmed throws in the log (throw_id is always 0). Was the ball thrown fast "
                         "enough (>= 1.5 m/s) and seen by both phones for >= 3 frames?")
    manual = read_landings(args.landings) if args.landings else None
    res = evaluate(throws, args.drag_k, manual)
    if not res:
        raise SystemExit("Throws were found but none had enough measured points to evaluate.")
    print_report(res, args.drag_k)
    save_plot(res, args.plot)
    if args.sweep_drag:
        ks = [round(0.02 * i, 2) for i in range(0, 16)]
        k_fit = drag_report(throws, ks)
        sweep_drag(throws, manual, ks)
        if k_fit is not None:
            print(f"\nRECOMMENDED: python3 live_tracker_split.py --cam 1 --drag-k {k_fit:.2f}  "
                  "(from the raw-point fit; the landing-error table above is a secondary check)")


if __name__ == "__main__":
    main()
