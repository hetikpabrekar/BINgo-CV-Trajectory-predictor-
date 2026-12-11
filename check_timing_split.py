"""
BINgo - Timing checks (roadmap step 6)

Two tests, because timing, not calibration, will dominate your tracking error once the
geometry is right (a 5 m/s ball and 15 ms of camera desync = about 8 cm).

  flash  How far apart in time do the two phones capture? Flip a light on and off ~25 times
         while BOTH phones see the lit area. Reports the offset in ms with its uncertainty,
         and whether it DRIFTS (see below). Also counts duplicated frames per phone.
  speed  Can the laptop keep up? Runs capture in a background thread plus YOLO on both halves
         and reports processing FPS and frame latency. Target: >= 25 FPS.

How to run the flash test
  1. Same phone settings as calibration (focus 0.74, exposure LOCKED, ISO/shutter fixed).
     With locked exposure the whole image gets brighter when the light comes on.
  2. Dim the room a bit. Aim a bright light (phone torch, desk lamp) at a wall or the ceiling
     so BOTH halves of the picture get clearly brighter when it is on. Do not point it into a
     lens: that saturates and you lose the sub-frame information.
  3. python3 check_timing_split.py flash --cam 1
     Switch the light on and off about 25-30 times, irregular rhythm, roughly 0.5-1 s on and
     0.5-1 s off. Do NOT use a regular rhythm (random timing relative to the frames is what
     makes the sub-frame estimate work). The window shows the live brightness and the number of
     usable flashes. Q or the time limit ends it.

How to read the result
  offset > 0 : the RIGHT phone's image is OLDER than the left one by that many ms
               (at the same composite frame the right picture shows the past).
  OBS composites by taking the newest frame each phone has delivered at every output tick.
  The two phones' clocks are not locked, so that offset can slowly DRIFT (phase beat) instead of
  being constant. The script tells you if it does. One average number is then only the middle
  of a moving range and the uncertainty it prints (range / spread) is the honest error.

Usage
    python3 check_timing_split.py flash --cam 1 [--seconds 60]
    python3 check_timing_split.py speed --cam 1 --model yolov8_model/weights/best.pt [--device mps]
Outputs: timing_offset.json (flash), printed table (both)
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bingo_split_common as bc

DUP_DIFF_GRAY = 0.05          # mean abs frame difference below this = the phone delivered a repeat
MIN_CONTRAST_GRAY = 6.0       # flash must change a half's mean brightness by at least this
PAIR_WINDOW_FRAMES = 4.0      # a left/right crossing pair must be this close
DRIFT_RANGE_FRAMES = 0.35     # running means (8 flashes each) spread wider than this = not constant
SPEED_TARGET_FPS = 25.0


# =====================================================================
# threaded capture (reused by the tracker later)
# =====================================================================

class LatestReader:
    """Reads the camera in a background thread and always hands out the NEWEST frame.
    Without this, slow processing makes OpenCV return stale queued frames (extra latency)."""

    def __init__(self, cam):
        self.cam = cam
        self.cond = threading.Condition()
        self.packet = None        # (seq, left, right, t)
        self.seq = 0
        self.dead = False
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop:
            ok, left, right, t = self.cam.read()
            with self.cond:
                if not ok:
                    self.dead = True
                    self.cond.notify_all()
                    return
                self.seq += 1
                self.packet = (self.seq, left, right, t)
                self.cond.notify_all()

    def get(self, after_seq=0, timeout=2.0):
        """Block until a frame newer than after_seq exists. -> packet or None (dead/timeout)."""
        with self.cond:
            end = time.time() + timeout
            while self.seq <= after_seq and not self.dead:
                left = end - time.time()
                if left <= 0:
                    return None
                self.cond.wait(left)
            return None if self.dead and self.seq <= after_seq else self.packet

    def stop(self):
        self._stop = True
        self.thread.join(timeout=2.0)


# =====================================================================
# flash analysis (pure functions; tested without a camera)
# =====================================================================

def normalize(x):
    x = np.asarray(x, float)
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return (x - lo) / max(hi - lo, 1e-9), float(hi - lo)


def find_edges(x, rising, e=0.5):
    """Time (in frame units) at which each clean on/off event happened.

    Model: frame k integrates light over [k-e, k] (e = exposure / frame interval). A frame whose
    normalized brightness is strictly between full-dark and full-bright straddles the switch, so
    the switch time is k - brightness*e. If no frame straddles it, the switch fell in the gap
    between two exposures, and the best guess is the middle of that gap (error up to +-(1-e)/2).
    Needs the signal fully dark (<0.2) before and fully bright (>0.8) after, so noise cannot trigger it."""
    s = x if rising else 1.0 - x
    edges, armed = [], False
    for k in range(len(s)):
        if s[k] < 0.2:
            armed = True
        elif s[k] > 0.8 and armed:
            i = k - 1
            if i < 0:
                armed = False
                continue
            if s[i] > 0.1:
                edges.append(i - float(s[i]) * e)          # straddling frame
            else:
                edges.append(i + (1.0 - e) / 2.0)          # fell in the gap before frame k
            armed = False
    return edges


def pair_edges(el, er):
    """Match each left edge with the nearest unused right edge within the window."""
    pairs, used = [], set()
    for a in el:
        best, bi = None, None
        for i, b in enumerate(er):
            if i in used:
                continue
            if abs(b - a) <= PAIR_WINDOW_FRAMES and (best is None or abs(b - a) < abs(best - a)):
                best, bi = b, i
        if best is not None:
            used.add(bi)
            pairs.append((a, best))
    return pairs


def analyze_flash(bl, br, frame_dt_s, frame_times_s=None, exposure_s=1/60):
    """bl, br: per-frame mean brightness of the left/right half. -> dict of results."""
    xl, cl = normalize(bl)
    xr, cr = normalize(br)
    e = float(np.clip(exposure_s / frame_dt_s, 0.05, 1.0))
    res = dict(contrast_left=cl, contrast_right=cr, ok=False, exposure_frames=e)
    if min(cl, cr) < MIN_CONTRAST_GRAY:
        res["problem"] = (f"The light changed the brightness too little (left {cl:.1f}, right {cr:.1f} gray "
                          f"levels; need >= {MIN_CONTRAST_GRAY:.0f}). Use a brighter light, dim the room, "
                          "and make sure BOTH halves see the lit area.")
        return res
    rows = []   # (kind, left_frame_index, offset_frames)
    for kind, rising in (("on", True), ("off", False)):
        for a, b in pair_edges(find_edges(xl, rising, e), find_edges(xr, rising, e)):
            rows.append((kind, a, b - a))
    res["n_on"] = sum(1 for r in rows if r[0] == "on")
    res["n_off"] = sum(1 for r in rows if r[0] == "off")
    if len(rows) < 6:
        res["problem"] = (f"Only {len(rows)} usable flash edges found (need >= 6, ~40 is good). Flip the "
                          "light on/off more times, with clear dark periods in between.")
        return res
    idx = np.array([r[1] for r in rows])
    off = np.array([r[2] for r in rows])
    order = np.argsort(idx)
    idx, off = idx[order], off[order]
    t = (idx * frame_dt_s) if frame_times_s is None else np.interp(idx, np.arange(len(frame_times_s)), frame_times_s)
    res.update(
        ok=True, n=len(off), frames=off, t_s=t, mean_frames=float(off.mean()), median_frames=float(np.median(off)),
        std_frames=float(off.std(ddof=1)), sem_frames=float(off.std(ddof=1) / np.sqrt(len(off))),
        min_frames=float(off.min()), max_frames=float(off.max()), dt_ms=frame_dt_s * 1000.0)
    on = np.array([r[2] for r in rows if r[0] == "on"])
    offs = np.array([r[2] for r in rows if r[0] == "off"])
    res["on_mean_frames"] = float(on.mean()) if len(on) else float("nan")
    res["off_mean_frames"] = float(offs.mean()) if len(offs) else float("nan")
    span = float(t[-1] - t[0])
    if span > 5 and len(off) >= 8:
        slope = float(np.polyfit(t, off, 1)[0])                  # frames per second
        res["slope_frames_per_s"] = slope
        res["trend_frames"] = slope * span
    # Per-flash noise is large by construction (when no frame straddles the switch the time is only
    # known to within a gap), so judge drift on chunk MEANS, not on single flashes.
    res["noise_frames"] = float(np.sqrt(2.0 / 12.0) * (1.0 - e))
    chunks = [off[i:i + 8].mean() for i in range(0, len(off) - 7, 8)]
    res["chunk_means_frames"] = [float(c) for c in chunks]
    res["drift_range_frames"] = float(max(chunks) - min(chunks)) if len(chunks) >= 3 else 0.0
    res["drifting"] = bool(len(chunks) >= 3 and res["drift_range_frames"] > DRIFT_RANGE_FRAMES)
    return res


def print_flash(res):
    if not res["ok"]:
        print("\nFLASH TEST FAILED: " + res["problem"])
        return
    dt = res["dt_ms"]
    f = lambda v: v * dt
    print("\n=================== CAMERA TIMING OFFSET ===================")
    print(f"Frame interval {dt:.1f} ms ({1000/dt:.1f} FPS composite).  Usable flash edges: {res['n']} "
          f"({res['n_on']} on, {res['n_off']} off)")
    print(f"Offset (right image older than left by): mean {f(res['mean_frames']):+.1f} ms, "
          f"median {f(res['median_frames']):+.1f} ms")
    print(f"Single-flash scatter: std {f(res['std_frames']):.1f} ms (expected from frame quantisation alone, "
          f"up to ~{f(res['noise_frames']):.1f} ms);  uncertainty of the mean (if constant) "
          f"+-{f(res['sem_frames']):.1f} ms")
    if res["chunk_means_frames"]:
        print("Average offset in consecutive groups of 8 flashes (ms): "
              + "  ".join(f"{f(c):+.0f}" for c in res["chunk_means_frames"]))
    if not np.isnan(res["on_mean_frames"]) and not np.isnan(res["off_mean_frames"]):
        d = abs(res["on_mean_frames"] - res["off_mean_frames"]) * dt
        print(f"Switch-on vs switch-off estimates differ by {d:.1f} ms"
              + ("  (large: light fade/lag or auto-exposure; trust the result less)" if d > 0.4 * dt else ""))
    if "trend_frames" in res:
        print(f"Trend over the run: {f(res['trend_frames']):+.1f} ms")
    if res["drifting"]:
        print("\nVERDICT: the offset is NOT constant. Its running average wanders over a range of "
              f"{f(res['drift_range_frames']):.0f} ms (phone clocks are not locked and OBS takes the "
              "newest frame of each). A fixed correction removes only the average. Residual position "
              f"error for a 5 m/s ball is up to about {500*f(res['drift_range_frames'])/2/1000:.0f} cm.")
        print("Practical options, in order: (1) apply the average anyway and let the Kalman filter's "
              "measurement noise absorb the rest; (2) rerun this test a few times over several minutes to "
              "see how fast it wanders; (3) later, put the ball-in-flight timing on a hardware cue "
              "(e.g. a flash at the start of each throw) if the error matters for catching.")
    else:
        print(f"\nVERDICT: offset is roughly constant. Correct for it: at the same composite frame, the right "
              f"image describes {f(res['mean_frames']):+.1f} ms EARLIER than the left. Uncertainty of that "
              f"number: +-{f(res['sem_frames']):.1f} ms (= about {500*f(res['sem_frames'])/1000:.1f} cm for a "
              "5 m/s ball).")
    print("=============================================================")


def save_flash(res, path, dup, fps):
    out = dict(offset_ms=res["mean_frames"] * res["dt_ms"], offset_median_ms=res["median_frames"] * res["dt_ms"],
               std_ms=res["std_frames"] * res["dt_ms"], sem_ms=res["sem_frames"] * res["dt_ms"],
               min_ms=res["min_frames"] * res["dt_ms"], max_ms=res["max_frames"] * res["dt_ms"],
               drift_range_ms=res["drift_range_frames"] * res["dt_ms"],
               chunk_means_ms=[v * res["dt_ms"] for v in res["chunk_means_frames"]],
               drifting=res["drifting"], n_edges=res["n"], frame_dt_ms=res["dt_ms"], composite_fps=fps,
               duplicate_fraction_left=dup[0], duplicate_fraction_right=dup[1],
               meaning="positive = right (cam1) image is OLDER than the left (cam0) image by offset_ms; "
                       "stamp cam1 measurements at frame_time - offset_ms (relative to cam0)",
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    Path(path).write_text(json.dumps(out, indent=2))
    print(f"Saved: {path}")


# =====================================================================
# flash capture
# =====================================================================

def run_flash(cam, seconds, show=True):
    bl, br, ts = [], [], []
    dup = [0, 0]
    prev = [None, None]
    start = time.perf_counter()
    last_count = 0
    while time.perf_counter() - start < seconds:
        ok, left, right, t = cam.read()
        if not ok:
            print("Camera stopped delivering frames.")
            break
        small = [cv2.resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                 for v in (left, right)]
        for c in (0, 1):
            if prev[c] is not None and float(np.abs(small[c] - prev[c]).mean()) < DUP_DIFF_GRAY:
                dup[c] += 1
            prev[c] = small[c]
        bl.append(float(small[0].mean())); br.append(float(small[1].mean())); ts.append(t)
        if show:
            if len(bl) % 30 == 0:
                dtm = float(np.median(np.diff(ts))) if len(ts) > 3 else 1 / 30
                r = analyze_flash(bl, br, dtm)
                last_count = r.get("n", 0) if r.get("ok") else 0
            if len(bl) % 3 == 0:
                cv2.imshow("BINgo timing - flip the light on/off (Q to stop)",
                           trace_image(bl, br, last_count, seconds - (time.perf_counter() - start)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    n = max(len(bl), 1)
    fps = (len(bl) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
    return np.array(bl), np.array(br), np.array(ts), (dup[0] / n, dup[1] / n), fps


def trace_image(bl, br, count, remaining, w=900, h=300, tail=300):
    img = np.full((h, w, 3), 30, np.uint8)
    for series, col in ((bl, (0, 255, 255)), (br, (255, 200, 0))):
        a = np.array(series[-tail:])
        if len(a) < 2:
            continue
        lo, hi = float(np.min(series)), float(np.max(series))
        y = h - 40 - (a - lo) / max(hi - lo, 1.0) * (h - 100)
        x = np.linspace(0, w - 1, len(a))
        cv2.polylines(img, [np.stack([x, y], 1).astype(np.int32)], False, col, 2)
    cv2.putText(img, f"yellow = left, blue = right   usable flash edges so far: {count}   {remaining:.0f}s left",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def report_duplicates(dup, fps):
    print(f"\nComposite frame rate measured: {fps:.1f} FPS.")
    print(f"(Unchanged-frame share in this still scene: left {100*dup[0]:.0f}%, right {100*dup[1]:.0f}%. "
          "A still scene looks like 'repeats', so ignore these two numbers; "
          "use  check_timing_split.py dup  with a waving hand for the real frame rate.)")


# =====================================================================
# speed test
# =====================================================================

def run_speed(reader, infer, seconds, show=False):
    """-> dict with processing FPS, capture FPS, latency stats. infer(left, right) does the work."""
    seq, n, lat, busy = 0, 0, [], []
    t0 = time.perf_counter()
    first_seq = None
    while time.perf_counter() - t0 < seconds:
        p = reader.get(seq, timeout=2.0)
        if p is None:
            break
        if first_seq is None:
            first_seq = p[0]
        seq, left, right, tcap = p
        a = time.perf_counter()
        infer(left, right)
        b = time.perf_counter()
        busy.append(b - a)
        lat.append(b - tcap)
        n += 1
        if show:
            cv2.imshow("speed test", cv2.resize(cv2.hconcat([left, right]), None, fx=0.3, fy=0.3))
            cv2.waitKey(1)
    el = time.perf_counter() - t0
    captured = (seq - first_seq + 1) if first_seq else 0
    return dict(proc_fps=n / el if el else 0.0, capture_fps=captured / el if el else 0.0,
                skipped_frac=1 - n / max(captured, 1), infer_ms=1000 * float(np.mean(busy)) if busy else 0.0,
                lat_mean_ms=1000 * float(np.mean(lat)) if lat else 0.0,
                lat_p95_ms=1000 * float(np.percentile(lat, 95)) if lat else 0.0, n=n)


def print_speed(r, imgsz, device):
    print("\n=================== PROCESSING SPEED ===================")
    print(f"Capture {r['capture_fps']:.1f} FPS | processed {r['proc_fps']:.1f} FPS "
          f"({100*r['skipped_frac']:.0f}% of frames skipped) | inference {r['infer_ms']:.0f} ms per frame pair "
          f"(imgsz {imgsz}, device {device})")
    print(f"Capture-to-result latency: mean {r['lat_mean_ms']:.0f} ms, 95th percentile {r['lat_p95_ms']:.0f} ms")
    if r["proc_fps"] >= SPEED_TARGET_FPS:
        print(f"PASS: >= {SPEED_TARGET_FPS:.0f} FPS. Every frame can be used.")
    else:
        print(f"BELOW TARGET ({SPEED_TARGET_FPS:.0f} FPS). Skipped frames mean gaps in the track "
              "(a 5 m/s ball moves 17 cm per skipped 1/30 s). Fixes, in order: --device mps (Apple GPU), "
              "smaller --imgsz (480), crop to a region of interest around the last ball position, "
              "a smaller YOLO model.")
    print("========================================================")



# =====================================================================
# duplicate-frame test (with motion, so a still scene cannot fake "repeats")
# =====================================================================

def analyze_dup(dl, dr, fps):
    """dl, dr: per-frame mean abs difference to the previous frame, for each half (waving a hand
    in front of BOTH phones the whole time). -> dict"""
    out = {}
    flags = []
    for name, d in (("left", np.asarray(dl, float)), ("right", np.asarray(dr, float))):
        d = d[1:]
        med = float(np.median(d))
        floor = max(0.05, 0.1 * float(np.percentile(d, 75)))
        dup = d < floor
        runs, cur = [], 1
        for v in dup:
            if v:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        runs = np.array(runs)
        out[name] = dict(motion=float(np.percentile(d, 75)), dup_frac=float(dup.mean()), unique_fps=float(fps * (1 - dup.mean())),
                         gap1=float((runs == 1).mean()), gap2=float((runs == 2).mean()), gap3p=float((runs >= 3).mean()),
                         longest_ms=float(runs.max() * 1000.0 / fps))
        flags.append(dup)
    both = float(np.mean(flags[0] & flags[1]))
    expected = float(np.mean(flags[0]) * np.mean(flags[1]))
    out["both_repeat"], out["both_expected_if_independent"] = both, expected
    return out


def print_dup(r, fps):
    print("\n=================== FRESH-FRAME TEST ===================")
    print(f"Composite rate {fps:.1f} FPS. Counting frames where a half did NOT change at all.")
    for name in ("left", "right"):
        x = r[name]
        print(f"{name:5s} phone: {100*x['dup_frac']:.0f}% repeated frames -> about {x['unique_fps']:.1f} real FPS | "
              f"new frame every 1/2/3+ composite frames: {100*x['gap1']:.0f}% / {100*x['gap2']:.0f}% / {100*x['gap3p']:.0f}% "
              f"| longest freeze {x['longest_ms']:.0f} ms | motion level {x['motion']:.1f}")
        if x["motion"] < 1.0:
            print(f"  WARNING: very little motion seen by the {name} phone; wave your hand harder and nearer, "
                  "otherwise this test cannot tell a repeat from a still scene.")
    print(f"Both halves repeated in the SAME composite frame: {100*r['both_repeat']:.0f}% "
          f"(about {100*r['both_expected_if_independent']:.0f}% expected if the phones were independent)")
    if r["both_repeat"] > 2 * r["both_expected_if_independent"] + 0.03:
        print("  -> repeats happen TOGETHER: OBS / the Mac is stalling or dropping whole output frames "
              "(CPU load, OBS output FPS, dropped frames in OBS Stats). Close other apps; check OBS Settings > Video.")
    else:
        print("  -> repeats are INDEPENDENT per phone: each phone/USB feed is delivering fewer real frames than 30 "
              "(phone low-light/auto frame rate, USB bandwidth, LensLink settings), not an OBS stall.")
    worst = min(r["left"]["unique_fps"], r["right"]["unique_fps"])
    print("\nWhy it matters: a repeated half shows the ball where it was 33+ ms ago (17 cm at 5 m/s) and mixes it with a "
          "fresh half from the other phone. Aim for >= 27 real FPS on both phones.")
    print("========================================================")


def run_dup(cam, seconds):
    dl, dr, prev, ts = [], [], [None, None], []
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        ok, left, right, t = cam.read()
        if not ok:
            break
        small = [cv2.resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
                 for v in (left, right)]
        for c, lst in ((0, dl), (1, dr)):
            lst.append(0.0 if prev[c] is None else float(np.abs(small[c] - prev[c]).mean()))
            prev[c] = small[c]
        ts.append(t)
        if len(ts) % 2 == 0:
            cv2.putText(left, "WAVE A HAND / BOARD in front of BOTH phones", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imshow("fresh-frame test (Q stops)", cv2.resize(cv2.hconcat([left, right]), None, fx=0.4, fy=0.4))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 30.0
    return dl, dr, fps



# =====================================================================
# end-to-end latency (screen flash -> frame arrives in Python)
# =====================================================================

def analyze_latency(ts, bl, br, toggles, exposure_s=1/60):
    """ts: frame read times; bl/br: half brightness; toggles: [(t_toggle, is_on)].
    For each toggle, find the matching brightness edge in each half and time it. -> dict per half"""
    ts = np.asarray(ts, float)
    dt = float(np.median(np.diff(ts)))
    e = float(np.clip(exposure_s / dt, 0.05, 1.0))
    out = {}
    for name, b in (("left", bl), ("right", br)):
        x, contrast = normalize(b)
        if contrast < MIN_CONTRAST_GRAY:
            out[name] = dict(ok=False, contrast=contrast)
            continue
        lat = []
        for rising in (True, False):
            for f in find_edges(x, rising, e):
                t_edge = float(np.interp(f, np.arange(len(ts)), ts))
                cands = [tt for tt, on in toggles if on == rising and 0 <= t_edge - tt < 1.0]
                if cands:
                    lat.append(t_edge - max(cands))
        out[name] = dict(ok=len(lat) >= 4, contrast=contrast, n=len(lat),
                         mean_ms=1000 * float(np.mean(lat)) if lat else float("nan"),
                         median_ms=1000 * float(np.median(lat)) if lat else float("nan"),
                         std_ms=1000 * float(np.std(lat)) if len(lat) > 1 else float("nan"),
                         max_ms=1000 * float(np.max(lat)) if lat else float("nan"),
                         min_ms=1000 * float(np.min(lat)) if lat else float("nan"))
    return out


def print_latency(res):
    print("\n=================== CAMERA-TO-PYTHON LATENCY ===================")
    anyok = False
    for name in ("left", "right"):
        r = res[name]
        if not r["ok"]:
            why = "did not see the screen flash (contrast too low)" if "n" not in r else f"only {r['n']} matched flashes"
            print(f"{name:5s} phone: {why}")
            continue
        anyok = True
        print(f"{name:5s} phone: median {r['median_ms']:.0f} ms, mean {r['mean_ms']:.0f} ms, std {r['std_ms']:.0f} ms, "
              f"range {r['min_ms']:.0f}..{r['max_ms']:.0f} ms ({r['n']} flashes)")
    if anyok:
        print("This is the delay between the screen changing and the frame reaching Python (phone -> USB -> LensLink -> "
              "OBS -> virtual camera -> OpenCV). It includes ~20-40 ms of the Mac screen's own delay, so the real "
              "number is that much SMALLER. Add your ~30 ms YOLO time: that is how stale every ball position is when you "
              "get it. A ball at 5 m/s moves 5 cm per 10 ms; the robot's motion planner must lead by this much. "
              "I do not know what your chain gives (phone-to-OBS chains are often 100-300 ms), which is why this is "
              "measured. If it is high, try the lowest-latency options: OBS source 'Use buffering' off, LensLink's "
              "low-latency setting, and no stabilization.")
    else:
        print("Neither phone saw the screen flash. Hold the Mac screen (brightness max) 20-40 cm in front of one phone lens.")
    print("================================================================")


def run_latency(cam, seconds):
    rng = np.random.default_rng(int(time.time()))
    win = "latency test: hold this screen in front of ONE phone (Q stops)"
    black = np.zeros((600, 900, 3), np.uint8)
    white = np.full((600, 900, 3), 255, np.uint8)
    cv2.imshow(win, black)
    cv2.waitKey(1)
    on, toggles = False, []
    next_t = time.perf_counter() + 2.0
    ts, bl, br = [], [], []
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        ok, left, right, t = cam.read()
        if not ok:
            break
        small = [cv2.resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                 for v in (left, right)]
        ts.append(t); bl.append(float(small[0].mean())); br.append(float(small[1].mean()))
        if time.perf_counter() >= next_t:
            on = not on
            cv2.imshow(win, white if on else black)
            toggles.append((time.perf_counter(), on))
            next_t = time.perf_counter() + rng.uniform(0.7, 1.5)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    return np.array(ts), np.array(bl), np.array(br), toggles


# =====================================================================
# main
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("flash", help="measure the camera-to-camera time offset")
    f.add_argument("--cam", type=int, default=1)
    f.add_argument("--calib", default=bc.DEFAULT_CALIBRATION)
    f.add_argument("--seconds", type=float, default=60.0)
    f.add_argument("--out", default="timing_offset.json")
    f.add_argument("--shutter-denom", type=float, default=60.0, help="phone shutter 1/N s (you use 1/60)")
    d = sub.add_parser("dup", help="are both phones really delivering fresh frames? (wave a hand meanwhile)")
    d.add_argument("--cam", type=int, default=1)
    d.add_argument("--calib", default=bc.DEFAULT_CALIBRATION)
    d.add_argument("--seconds", type=float, default=15.0)
    L = sub.add_parser("latency", help="delay from a screen flash to the frame arriving in Python")
    L.add_argument("--cam", type=int, default=1)
    L.add_argument("--calib", default=bc.DEFAULT_CALIBRATION)
    L.add_argument("--seconds", type=float, default=40.0)
    s = sub.add_parser("speed", help="threaded capture + YOLO throughput")
    s.add_argument("--cam", type=int, default=1)
    s.add_argument("--calib", default=bc.DEFAULT_CALIBRATION)
    s.add_argument("--model", default="yolov8_model/weights/best.pt")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--conf", type=float, default=0.3)
    s.add_argument("--device", default=None, help="e.g. mps (Apple GPU), cpu, 0")
    s.add_argument("--seconds", type=float, default=15.0)
    args = ap.parse_args()

    calib_size = None
    if Path(args.calib).exists():
        calib_size = bc.load_calibration(args.calib).size
    cam = bc.SplitCamera(args.cam, calib_size)
    try:
        if args.mode == "flash":
            print("Flip the light on/off ~25-30 times, irregular rhythm, both halves must see it.")
            bl, br, ts, dup, fps = run_flash(cam, args.seconds)
            report_duplicates(dup, fps)
            dt = float(np.median(np.diff(ts))) if len(ts) > 3 else 1 / 30.0
            res = analyze_flash(bl, br, dt, ts - ts[0], 1.0 / args.shutter_denom)
            print_flash(res)
            if res["ok"] and res["n"] >= 16:
                save_flash(res, args.out, dup, fps)
            elif res["ok"]:
                print(f"NOT SAVED: only {res['n']} usable flash edges (need >= 16). With this few the number is not "
                      "reliable, and the live tracker would otherwise load it. Delete any old timing_offset.json.")
        elif args.mode == "latency":
            print("Hold the Mac screen (brightness max) 20-40 cm in front of ONE phone lens. It will flash by itself.")
            ts, bl, br, tog = run_latency(cam, args.seconds)
            print_latency(analyze_latency(ts, bl, br, tog))
        elif args.mode == "dup":
            print("Wave your hand (or the board) continuously in front of BOTH phones for the whole run.")
            dl, dr, fps = run_dup(cam, args.seconds)
            print_dup(analyze_dup(dl, dr, fps), fps)
        else:
            try:
                from ultralytics import YOLO
            except ImportError:
                raise SystemExit("ultralytics is not installed: pip install ultralytics")
            if not Path(args.model).exists():
                raise SystemExit(f"YOLO weights not found: {args.model}")
            model = YOLO(args.model)
            kw = dict(imgsz=args.imgsz, conf=args.conf, verbose=False)
            if args.device:
                kw["device"] = args.device

            def infer(left, right):
                return model.predict([left, right], **kw)

            print("Warming up the model ...")
            ok, l, r, _ = cam.read()
            infer(l, r)
            infer(l, r)
            reader = LatestReader(cam)
            try:
                res = run_speed(reader, infer, args.seconds)
            finally:
                reader.stop()
            print_speed(res, args.imgsz, args.device or "default")
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()