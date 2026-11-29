"""Record a labelled gesture clip from the webcam.

Two modes:

1. Single gesture: repeat one gesture, marking each repeat yourself.
       python record_clip.py --gesture "Swiping Left" --pattern fast
       python record_clip.py --gesture "No gesture" --pattern idle    # no segments needed

2. Scripted sequence: the window tells you what to do next (which gesture, how
   fast, how long to stay still), so one clip can mix gestures, speeds and
   pause lengths. Use a preset or write your own script.
       python record_clip.py --preset mixed_speeds
       python record_clip.py --list-presets
       python record_clip.py --script "Thumb Up@slow; wait 4; Swiping Left@fast; wait 1; Swiping Right@fast; wait 3"

   Script steps (separated by ';'):
       <Gesture>[@slow|normal|fast]   do this gesture; press SPACE at start and end
       wait <seconds>                 stay still (counts down automatically)
       fidget <seconds>               move without gesturing (touch face, reach, shift)
   The clip saves itself when the last step finishes.

Keys: SPACE = mark gesture start/end, Q/Esc = stop and save, X = discard.

Saves to project_extension/clips/:
    <name>.mp4   the raw (unmirrored) camera frames, which is what the model sees
    <name>.json  gesture segments (label, speed, pause before) as frames and seconds
"""
import argparse
import json
import os
import time
from datetime import datetime

import cv2

from tsm_common import CATEGORIES, HERE, MASKED_CLASSES

CLIPS_DIR = os.path.abspath(os.path.join(HERE, "..", "clips"))
WINDOW_NAME = "Record clip"
# Target time from first SPACE (hand starts rising) to second SPACE (hand back
# down). Based on measured recordings: normal ~2 s, fast ~1-1.5 s.
SPEED_HINT = {"slow": "slow, ~3 s", "normal": "normal, ~2 s", "fast": "FAST, ~1 s"}
# Note on waits: the measured pause between gestures is the countdown plus ~1 s
# of reaction time, so "wait 1" gives ~2 s pauses and "wait 4" gives ~5 s.

# Every preset starts with 3 s of stillness so all methods start from a quiet state.
PRESETS = {
    "mixed_steady": (
        "Different gestures, normal speed, even 4 s pauses",
        "wait 3; Swiping Left; wait 4; Thumb Up; wait 4; Zooming In With Full Hand; wait 4; "
        "Swiping Right; wait 4; Drumming Fingers; wait 4; Thumb Up; wait 3",
    ),
    "short_waits": (
        "Same as mixed_steady but ~1 s pauses (only the wait changes)",
        "wait 3; Thumb Up; wait 1; Swiping Right; wait 1; Drumming Fingers; wait 1; "
        "Swiping Left; wait 1; Zooming In With Full Hand; wait 1; Thumb Up; wait 3",
    ),
    "fast_gestures": (
        "Same as mixed_steady but every gesture fast (only the speed changes)",
        "wait 3; Zooming In With Full Hand@fast; wait 4; Swiping Left@fast; wait 4; Thumb Up@fast; wait 4; "
        "Swiping Right@fast; wait 4; Drumming Fingers@fast; wait 4; Swiping Left@fast; wait 3",
    ),
    # Second takes: same gestures, waits and speeds as above, different order.
    "mixed_steady_b": (
        "mixed_steady with the gestures in a different order",
        "wait 3; Thumb Up; wait 4; Drumming Fingers; wait 4; Swiping Right; wait 4; "
        "Zooming In With Full Hand; wait 4; Thumb Up; wait 4; Swiping Left; wait 3",
    ), 
    "short_waits_b": (
        "short_waits with the gestures in a different order",
        "wait 3; Zooming In With Full Hand; wait 1; Swiping Left; wait 1; Thumb Up; wait 1; "
        "Drumming Fingers; wait 1; Thumb Up; wait 1; Swiping Right; wait 3",
    ),
    "fast_gestures_b": (
        "fast_gestures with the gestures in a different order",
        "wait 3; Swiping Right@fast; wait 4; Drumming Fingers@fast; wait 4; Swiping Left@fast; wait 4; "
        "Thumb Up@fast; wait 4; Swiping Left@fast; wait 4; Zooming In With Full Hand@fast; wait 3",
    ),
    "busy": (
        "No gestures: 15 s of moving without gesturing (touch face, reach, shift in chair)",
        "wait 3; fidget 15; wait 2",
    ),
    "mixed_speeds": (
        "Different gestures at different speeds",
        "wait 3; Swiping Left@slow; wait 3; Swiping Right@fast; wait 4; Thumb Up@fast; wait 3; "
        "Zooming In With Full Hand@slow; wait 4; Drumming Fingers@normal; wait 3; "
        "Swiping Left@fast; wait 3; Thumb Up@slow; wait 3",
    ),
    "mixed_pauses": (
        "Normal-speed gestures with very short to very long pauses",
        "wait 3; Thumb Up; wait 8; Swiping Left; wait 1; Swiping Right; wait 0.5; "
        "Zooming In With Full Hand; wait 6; Thumb Up; wait 1.5; Drumming Fingers; wait 10; "
        "Swiping Right; wait 3",
    ),
    "mixed_rapid": (
        "Fast gestures back to back with ~1 s gaps",
        "wait 3; Swiping Left@fast; wait 1; Swiping Right@fast; wait 1; Thumb Up@fast; wait 1; "
        "Zooming In With Full Hand@fast; wait 1; Swiping Left@fast; wait 1; Swiping Right@fast; "
        "wait 1; Thumb Up@fast; wait 3",
    ),
    "mixed_wakeup": (
        "Long stillness, then a sudden fast gesture (tests how fast adaptive sampling wakes up)",
        "wait 3; wait 7; Swiping Left@fast; wait 10; Thumb Up@fast; wait 10; "
        "Zooming In With Full Hand@fast; wait 10; Swiping Right@fast; wait 3",
    ),
    "mixed_distractors": (
        "Gestures separated by non-gesture movement (fidgeting)",
        "wait 3; Swiping Left; wait 1; fidget 4; wait 1; Thumb Up; wait 1; fidget 4; wait 1; "
        "Zooming In With Full Hand@fast; wait 1; fidget 4; wait 1; Swiping Right@slow; wait 1; "
        "fidget 4; wait 1; Drumming Fingers; wait 3",
    ),
}


def resolve_gesture(g: str) -> str:
    g = g.strip()
    if g.isdigit() and int(g) < len(CATEGORIES):
        return CATEGORIES[int(g)]
    for c in CATEGORIES:
        if c.lower() == g.lower():
            return c
    raise SystemExit(f"Unknown gesture {g!r}. Choose one of:\n" +
                     "\n".join(f"  {i:2d} {c}" for i, c in enumerate(CATEGORIES)))


def warn_if_masked(gesture):
    if CATEGORIES.index(gesture) in MASKED_CLASSES:
        print(f"Warning: the demo's smoothing never outputs '{gesture}', so it can't be detected.")


def parse_script(text):
    """'Thumb Up@slow; wait 4; fidget 3' -> list of step dicts."""
    steps = []
    for raw in text.split(";"):
        part = raw.strip()
        if not part:
            continue
        word = part.split()[0].lower()
        if word in ("wait", "fidget"):
            steps.append({"kind": word, "seconds": float(part.split()[1])})
            continue
        name, _, speed = part.partition("@")
        speed = (speed or "normal").strip().lower()
        if speed not in SPEED_HINT:
            raise SystemExit(f"Unknown speed {speed!r} in step {part!r} (use slow/normal/fast)")
        gesture = resolve_gesture(name)
        warn_if_masked(gesture)
        steps.append({"kind": "gesture", "label": gesture, "speed": speed})
    return steps


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gesture", help="single-gesture mode: gesture name or class index")
    mode.add_argument("--script", help="scripted mode: steps separated by ';' (see above)")
    mode.add_argument("--preset", choices=sorted(PRESETS), help="scripted mode with a built-in script")
    mode.add_argument("--list-presets", action="store_true", help="print the presets and exit")
    p.add_argument("--pattern", default=None,
                   help="motion tag used to group results (default: the speed in single mode, the preset name in scripted mode)")
    p.add_argument("--recorder", default="", help="who is in the clip (e.g. ivy); stored in the labels and clip name")
    p.add_argument("--name", default=None, help="clip name (default: <gesture or preset>_<pattern>_<timestamp>)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--out-dir", default=CLIPS_DIR)
    return p.parse_args()


def save_clip(out_dir, name, frames, fps, segments, gesture, pattern, script=None, recorder=""):
    """Write <name>.mp4 at the measured fps and <name>.json with the labels.

    segments: list of dicts with start_frame, end_frame, label, speed.
    """
    os.makedirs(out_dir, exist_ok=True)
    h, w = frames[0].shape[:2]
    video_path = os.path.join(out_dir, f"{name}.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    seg_out, prev_end = [], 0
    for s in segments:
        seg_out.append({
            "label": s["label"], "speed": s.get("speed", ""),
            "start_frame": s["start_frame"], "end_frame": s["end_frame"],
            "start_s": s["start_frame"] / fps, "end_s": s["end_frame"] / fps,
            "pause_before_s": (s["start_frame"] - prev_end) / fps,
        })
        prev_end = s["end_frame"]
    labels = {
        "video": f"{name}.mp4",
        "gesture": gesture,
        "pattern": pattern,
        "recorder": recorder,
        "fps": fps,
        "num_frames": len(frames),
        "duration_s": len(frames) / fps,
        "segments": seg_out,
        "script": script,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(labels, f, indent=2)
    return video_path


def put(img, text, y, colour, scale=0.7):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)


def main():
    args = parse_args()
    if args.list_presets:
        for k, (desc, text) in PRESETS.items():
            print(f"{k}\n  {desc}\n  {text}\n")
        return

    steps = None
    if args.gesture:
        gesture = resolve_gesture(args.gesture)
        warn_if_masked(gesture)
        pattern = args.pattern or ""
        tag = gesture.lower().replace(" ", "")
    else:
        script_text = PRESETS[args.preset][1] if args.preset else args.script
        steps = parse_script(script_text)
        gesture = "mixed" if any(s["kind"] == "gesture" for s in steps) else "No gesture"
        # "_b" takes share their original's pattern so evaluate.py groups them together.
        pattern = args.pattern or (args.preset.removesuffix("_b") if args.preset else "mixed")
        tag = args.preset or "script"
    name = args.name or "_".join(x for x in [args.recorder, tag, pattern if pattern not in tag else "",
                                              f"{datetime.now():%Y%m%d-%H%M%S}"] if x)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera (grant camera access to your terminal/VS Code).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Frames are kept in memory and written at the end, so the file's fps can be
    # the fps the camera actually delivered (webcams often don't hit their
    # nominal rate). That keeps frame index / fps aligned with real time.
    frames, stamps, segments = [], [], []
    seg_start = None
    discard = False
    step_i, step_t0 = 0, None  # scripted mode: current step and when it began
    print("SPACE = mark gesture start/end, Q/Esc = save, X = discard.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        frames.append(frame)
        stamps.append(now)
        i = len(frames) - 1
        if step_t0 is None:
            step_t0 = now

        # Scripted mode: auto-advance timed steps; stop after the last step.
        step = None
        if steps is not None:
            while step_i < len(steps) and steps[step_i]["kind"] != "gesture" \
                    and now - step_t0 >= steps[step_i]["seconds"]:
                step_i += 1
                step_t0 = now
            if step_i >= len(steps):
                break
            step = steps[step_i]

        view = frame[:, ::-1].copy()  # mirrored preview only
        in_seg = seg_start is not None
        red, green, amber = (0, 0, 255), (0, 170, 0), (0, 165, 255)
        if step is None:
            put(view, f"GESTURE ({gesture})" if in_seg else "idle", 30, red if in_seg else green)
        elif step["kind"] == "gesture":
            colour = red if in_seg else amber
            put(view, f"{'NOW' if in_seg else 'NEXT'}: {step['label']}", 30, colour)
            put(view, f"({SPEED_HINT[step['speed']]})  SPACE at {'end' if in_seg else 'start'}", 60, colour, 0.6)
        else:
            left = step["seconds"] - (now - step_t0)
            text = "HOLD STILL" if step["kind"] == "wait" else "FIDGET (no gesture)"
            put(view, f"{text}  {left:4.1f}s", 30, green if step["kind"] == "wait" else amber)
        put(view, f"step {step_i + 1}/{len(steps)}" if steps else f"segs: {len(segments)}", view.shape[0] - 40, (255, 255, 255), 0.55)
        put(view, f"t={now - stamps[0]:.1f}s   Q save  X discard", view.shape[0] - 14, (255, 255, 255), 0.55)
        if in_seg:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), red, 6)
        cv2.imshow(WINDOW_NAME, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and (step is None or step["kind"] == "gesture"):
            if seg_start is None:
                seg_start = i
            else:
                label = step["label"] if step else gesture
                speed = step["speed"] if step else pattern
                segments.append({"start_frame": seg_start, "end_frame": i, "label": label, "speed": speed})
                seg_start = None
                if step is not None:
                    step_i += 1
                    step_t0 = now
        elif key in (ord("q"), 27):
            break
        elif key == ord("x"):
            discard = True
            break

    cap.release()
    cv2.destroyAllWindows()
    if seg_start is not None:  # close an open segment at the last frame
        label = steps[step_i]["label"] if steps else gesture
        speed = steps[step_i]["speed"] if steps else pattern
        segments.append({"start_frame": seg_start, "end_frame": len(frames) - 1, "label": label, "speed": speed})
    if discard or len(frames) < 2:
        print("Discarded.")
        return
    if steps is not None and step_i < len(steps):
        print(f"Note: stopped early at step {step_i + 1}/{len(steps)}; saving what was recorded.")

    fps = (len(frames) - 1) / (stamps[-1] - stamps[0])
    path = save_clip(args.out_dir, name, frames, fps, segments, gesture, pattern,
                     script=None if steps is None else (PRESETS[args.preset][1] if args.preset else args.script),
                     recorder=args.recorder)
    print(f"Saved {len(frames)} frames at {fps:.1f} fps, {len(segments)} segment(s) -> {path}")
    if gesture != "No gesture" and not segments:
        print("Warning: no gesture segments marked; evaluate.py will treat this clip as all background.")


if __name__ == "__main__":
    main()
