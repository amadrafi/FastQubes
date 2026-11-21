# Phase 0: foundations

Every later phase is measured on the same recorded footage, not on live impressions.

## Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,solver,ml]"
source .venv/bin/activate
```

Python 3.12 is used because the training and Core ML export stack (torch, ultralytics,
coremltools) is installed there.

## Camera setup (Insta360 Link, monitor-mounted, looking down)

- Select the **physical** camera, not "Insta360 Virtual Camera". The virtual camera from
  Insta360 Link Controller is limited to 30 fps. `python scripts/camera_probe.py` lists every
  camera with its name and the frame rate it really delivers.
- In Insta360 Link Controller: turn off AI tracking, auto-framing and HDR; lock exposure, white
  balance and focus. Changing exposure or colour mid-solve breaks colour reading.
- Use bright, even light. A short shutter is what keeps fast turns sharp.
- Frame the area where your hands hold the cube so the cube is as large as possible.

## Recording clips

```bash
python scripts/record_session.py --camera 0 --tag near
```

`SPACE` starts and stops a clip, `t` sets the tag for the next clips, `q` quits. Clips go to
`data/raw/<date>/<tag>_<n>.mp4`, each with a `.json` sidecar holding the capture time of every
frame and the measured frame rate.

Clips to record for the baseline, about 10-20 s each, cube in view the whole time:

| tag | what to do |
|-----|-----------|
| `near` | cube close to the camera, rotate it slowly |
| `far` | cube at your normal solving distance and further, rotate it slowly |
| `hands` | hold the cube as you do when solving, fingers on it, rotate it |
| `slow_turns` | turn faces slowly |
| `fast_turns` | a normal-speed solve |
| `background` | a different desk surface or lighting |

## Evaluating a detector

```bash
python scripts/evaluate.py data/raw/<date> --detector classical
```

Reports, per clip and per tag, the share of frames where the cube was found, how often the
detection flickers, how large the cube was in frame, and the time per frame. The report is saved
as `eval_<detector>.json` next to the clips so later detectors can be compared against it.

`mlcube.capture.video.VideoFile` reads a clip with the same `frames()` interface as `Webcam`,
so any pipeline runs unchanged on recorded footage.
