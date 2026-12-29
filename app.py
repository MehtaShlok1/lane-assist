"""Upload page for the lane assist program.  Run:  streamlit run app.py"""
import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from lane_assist import (BirdsEye, Calibration, Config, auto_calibrate, lane_mask,
                         process_video, sample_frames, save_csv, summarize, video_info)

st.set_page_config(page_title="Lane assist", layout="wide")
st.title("Lane assist")
st.caption("Finds your lane in dashcam footage and warns when the car is about to "
           "leave it. For recorded video only.")


SAMPLES = {"Highway clip": "highway.mp4",
           "Simulated lane departure": "simulated_departure.mp4"}


# cache_resource shares one copy of the frames; cache_data would duplicate them
@st.cache_resource(show_spinner="Reading video...", max_entries=1)
def load(path):
    return sample_frames(path)


@st.cache_data(show_spinner="Finding the lane...", max_entries=20)
def calibrate(path, near_y):
    return auto_calibrate(load(path), near_y)


def use_sample(name):
    st.session_state.sample = name


def use_upload():
    st.session_state.sample = None


upload = st.file_uploader("Dashcam video", type=["mp4", "mov", "avi", "mkv", "m4v"],
                          on_change=use_upload)
st.write("No footage? Try a sample:")
for column, name in zip(st.columns([1, 1, 2]), SAMPLES):
    column.button(name, on_click=use_sample, args=(name,), width="stretch")

if "folder" not in st.session_state:
    st.session_state.folder = tempfile.mkdtemp()
folder = Path(st.session_state.folder)
sample = st.session_state.get("sample")
if sample:
    key = Path(SAMPLES[sample]).stem
    src = Path(__file__).parent / "samples" / SAMPLES[sample]
    st.info(f"Using sample: {sample}")
elif upload is not None:
    data = upload.getvalue()
    key = hashlib.md5(data).hexdigest()[:12]
    src = folder / f"{key}{Path(upload.name).suffix.lower()}"
    if not src.exists():
        src.write_bytes(data)
else:
    st.info("Start with a clear daytime highway clip, with the camera facing straight ahead.")
    st.stop()

try:
    info, frames = video_info(src), load(str(src))
except ValueError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Camera and car")
    hfov = st.slider("Horizontal field of view (degrees)", 30, 140, 60,
                     help="Check your camera's specs. This affects distance ahead and "
                          "curve radius, but not lane offset.")
    lane_w = st.number_input("Lane width (m)", 2.5, 4.5, 3.7, 0.1,
                             help="US highway lanes are 12 ft, about 3.7 m.")
    car_w = st.number_input("Vehicle width (m)", 1.4, 2.6, 1.85, 0.05)
    cam_off = st.number_input("Camera right of car center (m)", -1.0, 1.0, 0.0, 0.05)
    st.header("Warning")
    ttlc = st.slider("Warn when time to line is under (s)", 0.3, 2.5, 1.0, 0.1)
cfg = Config(lane_width_m=lane_w, vehicle_width_m=car_w, camera_offset_m=cam_off,
             hfov_deg=hfov, warn_ttlc_s=ttlc)

st.subheader("1. Line up the lane")
st.write("On a straight part of the road, the two red lines should lie on your lane's "
         "markings. In the top-down view the markings should then be vertical and parallel.")
near = st.slider("Lowest road row (keep it above the hood)", 0.60, 1.00, 0.90, 0.01)
cal = calibrate(str(src), near)
if cal is None:
    st.warning("Couldn't find the lane automatically. Set the lines by hand below.")
    cal = Calibration(near, 0.62, 0.15, 0.85, 0.44, 0.56)
index = st.slider("Preview frame", 0, len(frames) - 1, 0) if len(frames) > 1 else 0

if st.toggle("Adjust by hand"):
    # Keys include the clip and row so a new clip starts from its own calibration.
    tag = f"{key}-{near}"
    a, b = st.columns(2)
    clip = lambda v, lo, hi: float(np.clip(v, lo, hi))
    nl = a.slider("Bottom left", -0.5, 0.6, clip(cal.near_left, -0.5, 0.6), 0.005, key=f"nl{tag}")
    nr = b.slider("Bottom right", 0.4, 1.5, clip(cal.near_right, 0.4, 1.5), 0.005, key=f"nr{tag}")
    fl = a.slider("Top left", 0.2, 0.7, clip(cal.far_left, 0.2, 0.7), 0.005, key=f"fl{tag}")
    fr = b.slider("Top right", 0.3, 0.8, clip(cal.far_right, 0.3, 0.8), 0.005, key=f"fr{tag}")
    fy = st.slider("Top row", 0.3, 0.9, clip(cal.far_y, 0.3, 0.9), 0.005, key=f"fy{tag}")
    cal = Calibration(near, fy, nl, nr, fl, fr)

frame = frames[index]
h, w = frame.shape[:2]
try:
    eye = BirdsEye(cal, cfg, w, h)
except ValueError as e:
    st.error(str(e))
    st.stop()
preview = frame.copy()
corners = np.int32(eye.src)
for i, j in ((0, 3), (1, 2)):
    cv2.line(preview, tuple(map(int, corners[i])), tuple(map(int, corners[j])),
             (40, 40, 230), 3, cv2.LINE_AA)
bev = eye.warp(frame)
a, b, c = st.columns([5, 1.7, 1.7])
a.image(preview, channels="BGR", caption="Camera view")
b.image(bev, channels="BGR", caption=f"Top-down, {eye.length_m:.0f} m long")
c.image(lane_mask(bev, eye.mx) * 255, caption="Detected paint")

st.subheader("2. Run it")
length = info["frames"] / info["fps"] if info["frames"] else 600.0
limit = st.number_input("Seconds to process", 1.0, max(1.0, length),
                        max(1.0, min(60.0, length)))
if st.button("Process video", type="primary", key="process"):
    bar = st.progress(0.0, "Processing...")
    out = folder / f"{key}_out.mp4"
    log = process_video(src, out, cal, cfg, limit, lambda p: bar.progress(p, "Processing..."))
    bar.empty()
    save_csv(log, folder / f"{key}.csv")
    st.session_state.result = (key, log)

result = st.session_state.get("result")
if result and result[0] == key:
    log = result[1]
    video, table = (folder / f"{key}_out.mp4").read_bytes(), folder / f"{key}.csv"
    s = summarize(log)
    st.subheader("3. Results")
    st.video(video)
    a, b, c = st.columns(3)
    a.metric("Departure warnings", s["warnings"])
    b.metric("Frames with a lane found", f"{s['measured_pct']:.0f}%")
    c.metric("Frames processed", s["frames"])
    df = pd.DataFrame(log).set_index("time_s")
    st.write("Offset from lane center (m), positive is right")
    st.line_chart(df["offset_m"].astype(float), x_label="Time (s)", y_label="Offset (m)")
    st.write("Lane curvature (1/m), positive curves right")
    st.line_chart(df["curvature_1pm"].astype(float), x_label="Time (s)",
                  y_label="Curvature (1/m)")
    a, b = st.columns(2)
    a.download_button("Download video", video, "lane_assist.mp4", "video/mp4")
    b.download_button("Download data (CSV)", table.read_bytes(), "lane_assist.csv", "text/csv")
