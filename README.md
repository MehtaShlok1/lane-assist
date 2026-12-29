# Lane assist

Upload dashcam footage and get back a video with the lane marked, the car's position in the lane, and a warning when it is about to cross a line. Works on recorded video only. Don't use it to drive.

## Run it

Needs Python 3.10 or newer. In this folder:

    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac or Linux)
    pip install -r requirements.txt
    streamlit run app.py

A browser page opens. Upload a clip, check that the red lines sit on your lane, and press Process video.

No footage? The page has two sample clips to try.

Uploads are capped at 200 MB. For bigger files on your own computer, run `streamlit run app.py --server.maxUploadSize 1000`.

Without the page: `python lane_assist.py input.mp4 output.mp4 --hfov 60 --csv data.csv`

## How it works

1. Calibration. Canny edges and a Hough transform give a first guess at the lane lines. The program then refines it using the paint it detects in the top-down view.
2. Top-down warp. A perspective transform removes the narrowing effect of distance.
3. Scale. A lane of known width looks narrower the farther away it is. With the camera's field of view, that gives meters per pixel in both directions.
4. Paint detection. A top-hat filter keeps thin stripes that are brighter or yellower than the road beside them.
5. Lane fit. Both lines are fitted together as x = a*y^2 + b*y + c with shared a and b, because lane lines are parallel.
6. Drift. A Kalman filter estimates the car's offset and sideways speed.
7. Warning. Time to line crossing = distance from tire to line / sideways speed. It warns below 1 second by default.

Curvature is 2a / (1 + b^2)^1.5. Curve radius is 1 / curvature.

## Test

`python test_synthetic.py` draws a road with a known answer and compares. Results:

| Measurement | RMS error |
|---|---|
| Lane offset | 5.0 cm |
| Sideways speed | 0.058 m/s |
| Curvature | 0.000084 1/m (peak true value 0.00167) |

The tire reaches the line at 22.67 s and the warning comes at 21.83 s, with no false warnings before it. This is a clean, flat, drawn road, so expect larger errors on real video.

## Limits

- Lane width is assumed (3.7 m). If the real lane is 5% narrower, every distance is 5% off.
- Field of view affects distance ahead and curve radius. Look up your camera's value.
- It assumes a flat road and does not correct lens distortion. Wide-angle dashcams will be less accurate near the edges.
- Position is measured at the lowest road row, a few meters ahead of the camera, not at the front tires.
- Curves tighter than 120 m radius are rejected. Change MIN_RADIUS_M for city streets.
- It cannot see a turn signal, so a deliberate lane change also triggers a warning.
- Night, rain, snow and badly worn paint have not been tested.

## Credits

`samples/highway.mp4` is the challenge video from Udacity's [CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines), MIT License, Copyright (c) 2016-2018 Udacity, Inc. The full license is in `samples/LICENSE-udacity.txt`. It was recompressed for size. `samples/simulated_departure.mp4` was drawn by `test_synthetic.py`.
