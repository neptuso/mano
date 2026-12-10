# Hand tracking

Live hand landmarks, skeletons, and Open palm, Closed fist, Peace sign, and OK sign labels. Uses MediaPipe's pretrained Hand Landmarker and geometric gesture rules.

## Run

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hand_tracking.py
```

Or double-click `Start.command` on macOS after installing the dependencies.

Press Q or Escape to quit. Use `--camera 1` to select another camera. Allow camera access for your terminal app if prompted.

## Files

- `hand_tracking.py`: model loading, camera loop, tracking, and drawing.
- `gestures.py`: gesture rules and label stabilization.
- `models/hand_landmarker.task`: pretrained model, downloaded automatically if missing.
- `requirements.txt`: dependencies.
- `Start.command`: macOS launcher.
- `tests/`: camera-free regression checks.

## Check

```bash
python hand_tracking.py --self-test
python -m unittest discover -s tests -v
```

The self-test runs the real model on a blank frame without opening the camera. Live responsiveness and gesture accuracy still need a webcam check. The app requests 1280×720 at 30 FPS and limits inference images to 640 pixels wide; actual FPS depends on your hardware. Occlusion and unusual poses can cause recognition errors.
