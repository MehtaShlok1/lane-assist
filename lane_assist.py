"""Lane detection and departure warning for forward-facing dashcam video.

Everything after the bird's-eye warp is in meters, using vehicle axes:
  x = lateral, positive to the RIGHT of the vehicle centerline
  y = distance ahead, measured from the near edge of the bird's-eye view

Each lane line is x = a*y^2 + b*y + c, so at y = 0:
  c = lateral distance to the line, b = tan(heading), curvature = 2a/(1+b^2)^1.5

Command line:  python lane_assist.py input.mp4 output.mp4 --hfov 60
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np

BEV_W, BEV_H = 480, 640   # bird's-eye image size, pixels
VIEW_WIDTH_LANES = 2.4    # bird's-eye view is this many lane widths across


@dataclass
class Config:
    lane_width_m: float = 3.7       # assumed; sets the scale of every measurement
    vehicle_width_m: float = 1.85
    camera_offset_m: float = 0.0    # camera position right (+) of car centerline
    hfov_deg: float = 60.0          # camera horizontal field of view
    warn_ttlc_s: float = 1.0        # warn when time to line crossing drops below this
    min_drift_mps: float = 0.10     # ignore slower drift than this
    smooth_s: float = 0.25          # time constant for smoothing the lane fit


@dataclass
class Calibration:
    """Where the two lane lines sit in the image on a straight piece of road.

    Values are fractions of image width/height, so they survive resizing.
    """
    near_y: float
    far_y: float
    near_left: float
    near_right: float
    far_left: float
    far_right: float


# ---------------------------------------------------------------- calibration

def hough_calibrate(frames, near_y=0.90):
    """First guess at the calibration. Returns None if it can't find one.

    Hough line segments vote for a left and a right lane line. The median over
    many frames is used so that a few curves or passing cars don't matter.
    """
    left, right = [], []
    for frame in frames:
        h, w = frame.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 60, 160)
        edges[: int(0.58 * h)] = 0
        edges[int(near_y * h):] = 0
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180, 30,
                               minLineLength=int(0.05 * h), maxLineGap=int(0.03 * h))
        if segs is None:
            continue
        best = {"l": [], "r": []}
        for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4).astype(float):
            if abs(y2 - y1) < 1:
                continue
            m = (x2 - x1) / (y2 - y1)             # dx/dy
            x_near = x1 + m * (near_y * h - y1)
            if not 0.3 < abs(m) < 3.5:
                continue
            length = math.hypot(x2 - x1, y2 - y1)
            if m < 0 and -0.3 * w < x_near < 0.5 * w:
                best["l"].append((m, x_near, length))
            elif m > 0 and 0.5 * w < x_near < 1.3 * w:
                best["r"].append((m, x_near, length))
        if best["l"] and best["r"]:
            # the ego lane lines are the ones nearest the middle of the image
            for key, store, pick in (("l", left, max), ("r", right, min)):
                inner = pick(s[1] for s in best[key])
                group = [s for s in best[key] if abs(s[1] - inner) < 0.08 * w]
                weights = [s[2] for s in group]
                store.append(np.average([s[:2] for s in group], axis=0, weights=weights))
    if len(left) < 5:
        return None
    h, w = frames[0].shape[:2]
    (ml, xl), (mr, xr) = np.median(left, axis=0), np.median(right, axis=0)
    y_near = near_y * h
    y_vanish = y_near - (xr - xl) / (mr - ml)
    if not 0.25 * h < y_vanish < 0.75 * h:
        return None
    return _calibration(near_y, xl, ml, xr, mr, w, h)


def _calibration(near_y, xl, ml, xr, mr, w, h):
    y_near = near_y * h
    y_vanish = y_near - (xr - xl) / (mr - ml)
    y_far = y_vanish + 0.20 * (y_near - y_vanish)
    return Calibration(*(float(v) for v in (
        near_y, y_far / h, xl / w, xr / w,
        (xl + ml * (y_far - y_near)) / w, (xr + mr * (y_far - y_near)) / w)))


def auto_calibrate(frames, near_y=0.90):
    """Hough guess, then refine it using the paint seen in the top-down view.

    Edges also come from pavement cracks and shadows, which skews the first guess.
    Each refinement fits a straight line to each side separately and moves the
    calibration so the typical lane is vertical and parallel from above.
    """
    cal = hough_calibrate(frames, near_y)
    if cal is None:
        return None
    h, w = frames[0].shape[:2]
    cfg = Config()        # only the shape matters here, not the true scale
    for _ in range(4):
        eye, found = BirdsEye(cal, cfg, w, h), []
        for frame in frames:
            mask = lane_mask(eye.warp(frame), eye.mx)
            lane = find_lane(mask, eye, cfg.lane_width_m)
            if lane[0] is None or lane[1] is None:
                continue
            row = []
            for line in lane:
                xs, ys = search_near(mask, line, eye, 0.6)
                if len(xs) < 150 or np.ptp(ys) < 0.3 * BEV_H:
                    break
                y_m = (BEV_H - ys) * eye.my
                m, c = np.polyfit(y_m, (xs - eye.car_px) * eye.mx, 1)
                ends = np.array([0, eye.length_m])
                (x0, y0), (x1, y1) = eye.to_image(m * ends + c, ends)
                slope = (x1 - x0) / (y1 - y0)
                row += [x0 + slope * (near_y * h - y0), slope]
            if len(row) == 4:
                found.append(row)
        if len(found) < 5:
            break
        xl, ml, xr, mr = np.median(found, axis=0)
        new = _calibration(near_y, xl, ml, xr, mr, w, h)
        if not 0.25 < new.far_y < near_y or not new.far_left < new.far_right:
            break
        cal = new
    return cal


class BirdsEye:
    """Maps image pixels to a top-down view with a known scale in meters."""

    def __init__(self, cal: Calibration, cfg: Config, w: int, h: int):
        src = np.float32([[cal.near_left * w, cal.near_y * h],
                          [cal.near_right * w, cal.near_y * h],
                          [cal.far_right * w, cal.far_y * h],
                          [cal.far_left * w, cal.far_y * h]])
        near_px, far_px = src[1, 0] - src[0, 0], src[2, 0] - src[3, 0]
        if not (near_px > far_px > 2 and src[0, 1] > src[2, 1]):
            raise ValueError("Calibration lines must converge toward the horizon.")
        half = BEV_W / VIEW_WIDTH_LANES / 2
        cx = BEV_W / 2
        dst = np.float32([[cx - half, BEV_H], [cx + half, BEV_H],
                          [cx + half, 0], [cx - half, 0]])
        self.src = src
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = np.linalg.inv(self.M)
        # Pinhole camera on flat ground: a lane of width W looks w_px = f*W/Z wide,
        # so its apparent width at each row gives the distance Z to that row.
        f_px = (w / 2) / math.tan(math.radians(cfg.hfov_deg) / 2)
        self.near_dist_m = f_px * cfg.lane_width_m / near_px
        self.length_m = f_px * cfg.lane_width_m / far_px - self.near_dist_m
        self.mx = cfg.lane_width_m / (2 * half)   # meters per pixel, lateral
        self.my = self.length_m / BEV_H           # meters per pixel, ahead
        cam = cv2.perspectiveTransform(np.float32([[[w / 2, cal.near_y * h]]]), self.M)
        self.car_px = float(cam[0, 0, 0]) - cfg.camera_offset_m / self.mx

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.M, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)

    def to_image(self, x_m, y_m):
        px = np.float32(np.stack([np.asarray(x_m) / self.mx + self.car_px,
                                  BEV_H - np.asarray(y_m) / self.my], axis=-1))
        return cv2.perspectiveTransform(px[None], self.Minv)[0]


# ------------------------------------------------------------ lane line search

def lane_mask(bev, mx):
    """Keep thin stripes that are brighter or yellower than the road beside them.

    A top-hat filter compares each pixel with its own neighborhood, so it copes
    with shadows and pavement changes better than one fixed threshold.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(bev, (3, 3), 0), cv2.COLOR_BGR2LAB)
    width = max(9, int(round(0.45 / mx)) | 1)     # wider than any painted line
    kernel = np.ones((1, width), np.uint8)
    mask = np.zeros(bev.shape[:2], np.uint8)
    for channel, floor in ((lab[..., 0], 18), (lab[..., 2], 8)):
        hat = cv2.morphologyEx(channel, cv2.MORPH_TOPHAT, kernel)
        thresh = max(floor, float(hat.mean() + 2.0 * hat.std()))
        mask |= (hat > thresh).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 2), np.uint8))


def fit_lane(left_pts, right_pts, eye):
    """Fit both lines at once: same shape (a, b), separate positions (c).

    Lane lines are parallel, so sharing the shape lets a solid line steady a dashed
    one that shows only a single dash. Returns (left, right); a side without enough
    paint is None. Three passes drop outliers such as arrows and passing cars.
    """
    X, Y, S = [], [], []
    for side, (xs, ys) in enumerate((left_pts, right_pts)):
        X.append((xs - eye.car_px) * eye.mx)
        Y.append((BEV_H - ys) * eye.my)
        S.append(np.full(len(xs), side))
    X, Y, S = map(np.concatenate, (X, Y, S))
    keep = np.ones(len(X), bool)
    for _ in range(3):
        for side in (0, 1):
            if (keep & (S == side)).sum() < 120:
                keep &= S != side
        if keep.sum() < 300 or np.ptp(Y[keep]) < 0.4 * eye.length_m:
            return None, None
        A = np.stack([Y ** 2, Y, S == 0, S == 1], axis=1).astype(float)
        a, b, cl, cr = np.linalg.lstsq(A[keep], X[keep], rcond=None)[0]
        resid = np.abs(A @ (a, b, cl, cr) - X)
        used = [bool((keep & (S == side)).any()) for side in (0, 1)]
        keep = (resid < max(0.15, 2.5 * np.median(resid[keep]))) & np.array(used)[S]
    return (np.array([a, b, cl]) if used[0] else None,
            np.array([a, b, cr]) if used[1] else None)


def search_windows(mask, base_px, mx, n=12):
    """Climb from the bottom of the view, following one line window by window."""
    ys, xs = np.nonzero(mask)
    margin, step = 0.55 / mx, BEV_H // n
    center, slope, got = float(base_px), 0.0, []
    for i in range(n):
        top, bottom = BEV_H - (i + 1) * step, BEV_H - i * step
        idx = np.nonzero((ys >= top) & (ys < bottom) & (np.abs(xs - center) < margin))[0]
        got.append(idx)
        if len(idx) > 25:
            new = float(np.median(xs[idx]))
            if i:
                slope = 0.6 * slope + 0.4 * float(np.clip(new - center, -margin, margin))
            center = new
        center += slope
    idx = np.concatenate(got)
    return xs[idx], ys[idx]


def search_near(mask, coef, eye, margin_m=0.45):
    """Collect pixels close to the line found in the previous frame."""
    ys, xs = np.nonzero(mask)
    pred = np.polyval(coef, (BEV_H - ys) * eye.my) / eye.mx + eye.car_px
    near = np.abs(xs - pred) < margin_m / eye.mx
    return xs[near], ys[near]


def find_lane(mask, eye, lane_width_m):
    """Find the lane from scratch, using no earlier frame."""
    weight = np.linspace(0.4, 1.0, BEV_H)[:, None]      # nearby paint counts more
    hist = np.convolve((mask * weight).sum(axis=0), np.ones(9) / 9, "same")
    reach, car = 1.1 * lane_width_m / eye.mx, eye.car_px
    points = []
    for lo, hi in ((car - reach, car), (car, car + reach)):
        lo, hi = int(np.clip(lo, 0, BEV_W - 1)), int(np.clip(hi, 1, BEV_W))
        if hi <= lo or hist[lo:hi].max() < 8:
            return None, None
        points.append(search_windows(mask, lo + int(hist[lo:hi].argmax()), eye.mx))
    return fit_lane(*points, eye)


# ------------------------------------------------------------------- tracking

class DriftFilter:
    """Kalman filter with state [lateral offset, lateral speed]."""

    def __init__(self, meas_std=0.05, accel_std=0.6):
        self.r, self.q, self.x = meas_std ** 2, accel_std ** 2, None

    def update(self, z, dt):
        if self.x is None:
            self.x, self.P = np.array([z, 0.0]), np.diag([self.r, 0.25])
            return self.x
        F = np.array([[1, dt], [0, 1]])
        G = np.array([dt * dt / 2, dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.outer(G, G) * self.q
        K = self.P[:, 0] / (self.P[0, 0] + self.r)
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0])
        return self.x


class LaneAssist:
    MAX_COAST_S = 0.6     # hold the last good lane this long, then give up
    SETTLE_S = 0.5        # no warnings until the lane has been tracked this long
    MIN_RADIUS_M = 120.0  # reject tighter curves; lower this for city streets

    def __init__(self, cal, cfg, w, h, fps):
        self.cfg, self.dt = cfg, 1.0 / fps
        self.eye = BirdsEye(cal, cfg, w, h)
        self.reset()

    def reset(self):
        self.lines, self.drift, self.missed = None, DriftFilter(), 0
        self.age = 0.0        # seconds since the lane was acquired

    def _detect(self, mask):
        """Return (left, right) for this frame, or None if nothing believable."""
        W = self.cfg.lane_width_m
        if self.lines is None:
            left, right = find_lane(mask, self.eye, W)
            if left is None or right is None:
                return None
        else:
            left, right = fit_lane(*(search_near(mask, c, self.eye) for c in self.lines),
                                   self.eye)
            if left is None and right is None:
                return None
            # one line lost: place it from the other using the last known width
            width = np.array([0, 0, self.lines[1][2] - self.lines[0][2]])
            left = right - width if left is None else left
            right = left + width if right is None else right
        if not 0.70 * W < right[2] - left[2] < 1.35 * W:
            return None
        if abs(2 * left[0]) > 1 / self.MIN_RADIUS_M:
            return None
        return left, right

    def process(self, frame):
        cfg = self.cfg
        mask = lane_mask(self.eye.warp(frame), self.eye.mx)
        found = self._detect(mask)
        if found is not None:
            self.missed = 0
            if self.lines is None:
                self.lines = found
            else:
                k = 1 - math.exp(-self.dt / cfg.smooth_s)
                self.lines = tuple((1 - k) * p + k * n for p, n in zip(self.lines, found))
        else:
            self.missed += 1
            if self.lines is not None and self.missed * self.dt > self.MAX_COAST_S:
                self.reset()
        out = {"tracking": self.lines is not None, "measured": found is not None,
               "warning": "", "mask": mask}
        if self.lines is None:
            return out

        # Position comes from the raw fit because the Kalman filter smooths it;
        # filtering the already smoothed fit would add lag to the warning.
        raw = found if found is not None else self.lines
        if raw[0][2] > 0 or raw[1][2] < 0:   # car center crossed a line: lane change
            self.reset()
            out.update(tracking=False, measured=False)
            return out
        self.age += self.dt
        left, right = self.lines
        width = float(right[2] - left[2])
        if found is not None:
            self.drift.update(-(raw[0][2] + raw[1][2]) / 2, self.dt)
        offset, speed = self.drift.x
        center = (left + right) / 2
        curvature = 2 * center[0] / (1 + center[1] ** 2) ** 1.5

        margin = width / 2 - cfg.vehicle_width_m / 2
        gap_l, gap_r = margin + offset, margin - offset   # tire to line, each side
        side, gap = ("RIGHT", gap_r) if speed > 0 else ("LEFT", gap_l)
        ttlc = max(gap, 0) / abs(speed) if abs(speed) > cfg.min_drift_mps else math.inf
        if self.age < self.SETTLE_S:
            pass
        elif min(gap_l, gap_r) < 0:
            out["warning"] = "LEFT" if gap_l < gap_r else "RIGHT"
        elif ttlc < cfg.warn_ttlc_s:
            out["warning"] = side
        out.update(offset_m=float(offset), drift_mps=float(speed), lane_width_m=width,
                   gap_left_m=float(gap_l), gap_right_m=float(gap_r), ttlc_s=float(ttlc),
                   heading_deg=math.degrees(math.atan(center[1])),
                   curvature_1pm=float(curvature))
        return out

    # ----------------------------------------------------------------- drawing

    def draw(self, frame, r):
        img = frame.copy()
        h, w = img.shape[:2]
        s = h / 720
        color = (60, 60, 230) if r["warning"] else (110, 190, 60)
        if r["tracking"]:
            y = np.linspace(0, self.eye.length_m, 40)
            l, rt = (self.eye.to_image(np.polyval(c, y), y) for c in self.lines)
            layer = img.copy()
            cv2.fillPoly(layer, [np.int32(np.vstack([l, rt[::-1]]))], color)
            img = cv2.addWeighted(layer, 0.32, img, 0.68, 0)
            for line in (l, rt):
                cv2.polylines(img, [np.int32(line)], False, color, max(2, int(5 * s)),
                              cv2.LINE_AA)
            k = r["curvature_1pm"]
            radius = "straight" if abs(k) < 1 / 3000 else \
                f"{1 / abs(k):.0f} m {'right' if k > 0 else 'left'}"
            side = "right" if r["offset_m"] >= 0 else "left"
            ttlc = f"{r['ttlc_s']:.1f} s" if r["ttlc_s"] < 10 else "> 10 s"
            rows = [f"Offset: {abs(r['offset_m']):.2f} m {side} of center",
                    f"Drift: {r['drift_mps']:+.2f} m/s",
                    f"Time to line: {ttlc}", f"Curve radius: {radius}"]
        else:
            rows = ["No lane found"]
        pad, step = int(14 * s), int(30 * s)
        box = img[:pad * 2 + step * len(rows), : int(430 * s)]
        box[:] = (box * 0.35).astype(np.uint8)
        for i, text in enumerate(rows):
            cv2.putText(img, text, (pad, pad + int(22 * s) + i * step),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, (255, 255, 255),
                        max(1, round(2 * s)), cv2.LINE_AA)
        if r["warning"]:
            text = f"LANE DEPARTURE {r['warning']}"
            size, thick = 1.3 * s, max(2, round(3 * s))
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0]
            org = ((w - tw) // 2, int(0.30 * h))
            cv2.rectangle(img, (org[0] - pad, org[1] - int(42 * s)),
                          (org[0] + tw + pad, org[1] + pad), (40, 40, 200), -1)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size,
                        (255, 255, 255), thick, cv2.LINE_AA)
        return img


# ------------------------------------------------------------------ video I/O

def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    info = dict(fps=fps if 1 < fps < 240 else 30.0,
                frames=max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def output_size(w, h, max_h=720):
    scale = min(1.0, max_h / h)
    return int(w * scale) // 2 * 2, int(h * scale) // 2 * 2


def sample_frames(path, n=30):
    info = video_info(path)
    size = output_size(info["w"], info["h"])
    every = max(1, info["frames"] // n)
    cap, out, i = cv2.VideoCapture(str(path)), [], 0
    while len(out) < n and cap.grab():
        if i % every == 0:
            ok, frame = cap.retrieve()
            if ok:
                out.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if not out:
        raise ValueError("The video has no readable frames.")
    return out


FIELDS = ["time_s", "tracking", "measured", "warning", "offset_m", "drift_mps",
          "ttlc_s", "gap_left_m", "gap_right_m", "lane_width_m", "heading_deg",
          "curvature_1pm"]


def process_video(src, dst, cal, cfg, max_seconds=None, progress=None):
    """Write the annotated H.264 video and return one record per frame."""
    info = video_info(src)
    size, fps = output_size(info["w"], info["h"]), info["fps"]
    total = info["frames"] or 1
    if max_seconds:
        total = min(total, int(max_seconds * fps))
    assist = LaneAssist(cal, cfg, *size, fps)
    writer = imageio_ffmpeg.write_frames(str(dst), size, pix_fmt_in="bgr24", fps=fps,
                                         codec="libx264", macro_block_size=2)
    writer.send(None)
    cap, log, i = cv2.VideoCapture(str(src)), [], 0
    try:
        while not max_seconds or i < max_seconds * fps:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            r = assist.process(frame)
            writer.send(np.ascontiguousarray(assist.draw(frame, r)))
            log.append({"time_s": i / fps, **{k: r.get(k) for k in FIELDS[1:]}})
            i += 1
            if progress and i % 10 == 0:
                progress(min(1.0, i / total))
    finally:
        writer.close()
        cap.release()
    return log


def summarize(log):
    events, last = 0, -math.inf
    for r in log:
        if r["warning"]:
            events += r["time_s"] - last > 1.0     # gaps under 1 s are one event
            last = r["time_s"]
    n = max(1, len(log))
    return dict(frames=len(log), warnings=events,
                measured_pct=100 * sum(bool(r["measured"]) for r in log) / n)


def save_csv(log, path):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(log)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--hfov", type=float, default=60, help="camera horizontal FOV, degrees")
    p.add_argument("--near", type=float, default=0.90,
                   help="lowest road row to use, as a fraction of height (stay above the hood)")
    p.add_argument("--lane-width", type=float, default=3.7, help="meters")
    p.add_argument("--csv", help="also save per-frame measurements here")
    a = p.parse_args()
    cal = auto_calibrate(sample_frames(a.input), a.near)
    if cal is None:
        raise SystemExit("Auto-calibration failed. Use the app and set the lines by hand.")
    log = process_video(a.input, a.output, cal, Config(hfov_deg=a.hfov,
                                                       lane_width_m=a.lane_width))
    if a.csv:
        save_csv(log, a.csv)
    print(summarize(log))


if __name__ == "__main__":
    main()
