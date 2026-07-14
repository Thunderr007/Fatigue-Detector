# Fatigue Detector

Real-time **webcam fatigue detection** using MediaPipe Face Mesh. Watches eye aspect ratio (EAR) and mouth aspect ratio (MAR) to flag drowsiness and yawning, with on-screen warnings and a Windows beep alert.

## First-time setup checklist

1. Install **Python 3.10+** and make sure it is on your PATH.
2. Plug in / enable a **webcam**.
3. Open a terminal in this folder.
4. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

5. Run the detector:

   ```bash
   python "fatigue_detector_1080p (2).py"
   ```

6. Face the camera. Press **`q`** in the video window to quit.

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| Python 3.10+ | [python.org](https://www.python.org/downloads/) |
| Webcam | Default device index `0` |
| Windows | Uses `winsound.Beep` for alerts (other OS: alert falls back to console text) |
| Packages | `opencv-python`, `mediapipe`, `numpy`, `scipy` (see `requirements.txt`) |

## Quick start (Windows)

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python "fatigue_detector_1080p (2).py"
```

## Features

- **Drowsiness detection** — low EAR over consecutive frames triggers “WAKE UP!” + beep
- **Eyes-closed timer** — red overlay if eyes stay closed longer than ~3 seconds
- **Yawn detection** — high MAR over consecutive frames; yawn count on screen
- **Live metrics** — EAR, MAR, total yawns, total eyes-closed time
- **1080p capture** — requests 1920×1080 from the camera (falls back to what the device supports)
- **Landmark overlay** — eye and mouth points drawn on the face mesh

## How it works

```
Webcam → OpenCV frames → MediaPipe Face Mesh landmarks
                      → EAR (eyes) + MAR (mouth)
                      → thresholds / consecutive frames
                      → visual alert + Windows beep
```

## Project files

```
.
├── fatigue_detector_1080p (2).py   # Main application
├── requirements.txt                # Python dependencies
└── README.md
```

## Controls

| Key / action | Effect |
|--------------|--------|
| Face the camera | Face mesh tracking starts |
| Close eyes / yawn | Triggers drowsy / yawn logic |
| `q` | Quit and print session summary |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Activate `venv` and run `pip install -r requirements.txt` |
| Camera not opening / black frame | Close other apps using the webcam; try another camera or check Windows privacy settings for camera access |
| “No face detected” | Improve lighting; face the camera directly; move closer |
| Low FPS | Lower lighting demand or close other heavy apps; 1080p is heavier than 720p |
| No beep on alert | `winsound` is Windows-only; check volume / do not disturb |
| Script name looks odd | Keep the quotes when running: `python "fatigue_detector_1080p (2).py"` |

## Notes / limitations

- Tuned thresholds (`EYE_AR_THRESH`, `MOUTH_AR_THRESH`, frame counts) may need adjustment per person / camera.
- Best as a **demo / research prototype**, not a certified safety system.
- Alert sound path is Windows-first.

## License

Personal / educational project. Use and adapt freely for coursework unless your course requires otherwise.
