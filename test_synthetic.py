"""Check the pipeline against a drawn road where the right answer is known.

A pinhole camera looks at a flat road. The car weaves and the road curves by
known amounts, so measured offset, drift and curvature can be compared to truth.

Run:  python test_synthetic.py
"""
import math
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from lane_assist import Config, auto_calibrate, process_video, sample_frames, summarize

W, H, FPS, SECONDS = 1280, 720, 30, 24
HFOV, CAM_H, HORIZON, SPEED = 60.0, 1.3, 0.50 * H, 27.0
LANE = 3.7
F = (W / 2) / math.tan(math.radians(HFOV) / 2)


def truth(t):
    """Offset (m), lateral speed (m/s), road curvature (1/m) at time t."""
    amp, w = 0.45, 2 * math.pi / 8
    offset, speed = amp * math.sin(w * t), amp * w * math.cos(w * t)
    if t > 20:                                   # one real departure at the end
        offset += 0.5 * (t - 20)
        speed += 0.5
    curve = 0.0 if t < 8 else (1 / 600) * math.sin(2 * math.pi * (t - 8) / 16)
    return offset, speed, curve


def render(t, rng):
    offset, speed, k = truth(t)
    img = np.full((H, W, 3), (150, 130, 110), np.uint8)
    rows = np.arange(int(HORIZON) + 4, H)
    Z = F * CAM_H / (rows - HORIZON)
    img[rows[0]:] = (70, 72, 74)
    for i, (row, z) in enumerate(zip(rows, Z)):
        heading = speed / SPEED                  # car points slightly along its drift
        center = -offset - heading * z + 0.5 * k * z * z
        for n, dashed, color in ((-0.5, False, (60, 190, 230)), (0.5, True, (225, 225, 225)),
                                 (1.5, False, (225, 225, 225))):
            if dashed and (z + SPEED * t) % 12.2 > 3.05:      # 10 ft dash, 30 ft gap
                continue
            x = center + n * LANE
            a, b = (int(round(W / 2 + F * (x + d) / z)) for d in (-0.06, 0.06))
            if b >= 0 and a < W:
                img[row, max(a, 0):max(b, a + 1)] = color
    noise = rng.normal(0, 6, (H, W, 1))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(0)
    folder = Path(tempfile.mkdtemp())
    src, dst = folder / "road.mp4", folder / "road_out.mp4"
    out = imageio_ffmpeg.write_frames(str(src), (W, H), pix_fmt_in="bgr24", fps=FPS)
    out.send(None)
    for i in range(FPS * SECONDS):
        out.send(render(i / FPS, rng))
    out.close()

    cal = auto_calibrate(sample_frames(src))
    assert cal is not None, "auto-calibration failed"
    log = process_video(src, dst, cal, Config(hfov_deg=HFOV))

    # Skip 1 s of filter settling; stop at 22 s, before the tire crosses.
    rows = [r for r in log if 1 < r["time_s"] < 22 and r["tracking"]]
    T = np.array([truth(r["time_s"]) for r in rows])
    M = np.array([[r["offset_m"], r["drift_mps"], r["curvature_1pm"]] for r in rows])
    err = M - T
    rms = np.sqrt((err ** 2).mean(axis=0))
    print(f"offset RMS error     {rms[0] * 100:.1f} cm (bias {err[:, 0].mean() * 100:+.1f})")
    print(f"drift RMS error      {rms[1]:.3f} m/s")
    print(f"curvature RMS error  {rms[2]:.6f} 1/m (peak true value {1 / 600:.6f})")

    margin = LANE / 2 - Config().vehicle_width_m / 2
    cross = next(i / FPS for i in range(FPS * SECONDS) if abs(truth(i / FPS)[0]) > margin)
    warned = [r["time_s"] for r in log if r["warning"]]
    early = [t for t in warned if t < cross - 2.0]
    print(f"tire reaches line    {cross:.2f} s")
    print(f"first warning        {warned[0]:.2f} s" if warned else "no warning")
    print(f"false warnings       {len(early)} frames")
    print(summarize(log), "\noutput:", dst)
    assert rms[0] < 0.10 and rms[1] < 0.15 and rms[2] < 4e-4
    assert warned and not early and warned[0] < cross
    print("PASS")


if __name__ == "__main__":
    main()
