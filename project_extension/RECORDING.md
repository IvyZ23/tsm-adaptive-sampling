# Recording guide

How to record the test clips for the adaptive-sampling project. About 15–20 minutes.

## What to record

| Who | Clips |
|---|---|
| Everyone | `mixed_steady`, `short_waits`, `fast_gestures` and their second takes `mixed_steady_b`, `short_waits_b`, `fast_gestures_b` (same gestures, different order) |
| One person only | `busy` (15 s, no gestures) |

## 1. Setup (once)

```bash
git clone https://github.com/IvyZ23/tsm-adaptive-sampling.git
cd tsm-adaptive-sampling/project_extension/code
conda create -n tsm python=3.11 -y
conda activate tsm
pip install -r ../requirements.txt
```

## 2. Camera position (same for everyone)

The model was trained on webcam videos of people sitting in front of their computer, so match that:

- **Head and shoulders in frame**, face roughly in the upper-middle of the picture, like a video call.
- Sit at normal laptop distance, about an arm's length. Don't lean in close; a hand that fills the frame is harder for the model.
- Gesture **between chest and shoulder height, in the middle** of the frame, in front of your body. The model ignores the left and right edges of the picture.
- Even lighting on your face and hands, no window or bright lamp behind you.
- Rest your gesturing hand just **below the frame** between gestures. Keep your other hand on the **space bar**.

## 3. Check the camera and swipe direction

```bash
python baseline.py --source 0
```

The first time, allow camera access for your terminal or VS Code (on a Mac: System Settings → Privacy & Security → Camera, then restart the app).

Do one **Swiping Left** (sweep your open hand from your right to your left). If it shows "Swiping Right" instead, sweep the other way for every swipe in your recordings. Press `Q` to close.

## 4. Record

Replace `yourname` with your first name (this keeps everyone's clips separate):

```bash
python record_clip.py --recorder yourname --preset mixed_steady
python record_clip.py --recorder yourname --preset short_waits
python record_clip.py --recorder yourname --preset fast_gestures

python record_clip.py --recorder yourname --preset mixed_steady_b
python record_clip.py --recorder yourname --preset short_waits_b
python record_clip.py --recorder yourname --preset fast_gestures_b

# one person only
python record_clip.py --recorder yourname --preset busy
```

The window tells you what to do, and each clip saves itself at the end:

| Prompt | What to do |
|---|---|
| Green **HOLD STILL 3.2s** | Stay still until the countdown ends |
| Amber **NEXT: Thumb Up (normal, ~2 s)** | Press **SPACE** as your hand starts rising, do the gesture, press **SPACE** again once your hand is back down |
| Red border | You're inside a marked gesture |
| Amber **FIDGET (no gesture)** | (`busy` clip only) Move without making any gesture: touch your face, scratch your head, reach for a cup, shift in your chair. No SPACE presses. |

**Be consistent with SPACE:** press it as your hand *starts rising* and again once it's *back down*. The timing is used to measure how quickly the model recognises each gesture.

**Target timings** (so everyone's clips match):

| | Target |
|---|---|
| Normal gesture, SPACE to SPACE | ~2 s |
| Fast gesture, SPACE to SPACE | ~1 s |
| Pause between gestures in `short_waits` | ~2 s |
| Pause between gestures in `mixed_steady` / `fast_gestures` | ~5 s |

You don't need to time the pauses yourself: the countdown is set so that, with the second or so it takes to react and start moving, you land on ~2 s and ~5 s. Just start the gesture as soon as the countdown disappears.

Made a mistake? Press `X` to discard and run the same command again. `Q` stops early and saves.

## 5. Gestures

Times are from first SPACE to second SPACE, including raising and lowering your hand.

| Gesture | Normal (~2 s) | Fast (~1 s) |
|---|---|---|
| **Swiping Left** | Raise an open hand on your right side, palm facing the camera, sweep it across to your left at a relaxed pace, lower it | Raise, quick flick across, drop |
| **Swiping Right** | Same, starting on your left and sweeping right | Raise, quick flick across, drop |
| **Thumb Up** | Raise a fist with thumb pointing up, knuckles facing the camera, hold about 1 s, lower | Up and straight back down, no hold |
| **Zooming In With Full Hand** | Hand in the middle of the frame, fingertips pinched together toward the camera, spread all fingers wide, lower | Raise, one quick burst open, drop |
| **Drumming Fingers** | Palm down at chest height, tap fingers one after another as if on a table, for about 1 s, lower | One quick pass of the fingers, drop |

## 6. Check and share

Each clip creates an `.mp4` and a `.json` in `project_extension/clips/`. Open a `.json` and check that `"fps"` is around 30 (anything from 20 to 30 is fine; tell the project maintainer if it's much lower).

Then push the clips. Always keep each `.mp4` together with its `.json`:

```bash
cd ..                      # back to project_extension
git pull --rebase
git add clips
git commit -m "Add clips from yourname"
git push
```

You need collaborator access to the repo to push; ask the project maintainer if `git push` says "Repository not found".

Don't run the evaluation yourself; all results are run on one computer so the timing numbers are comparable.
