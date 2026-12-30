import mediapipe as mp
import numpy as np

from .form_utils import PRAISE
from .video_utils import detect_poses

mp_pose = mp.solutions.pose
SMOOTHING_WINDOW = 3
MIN_DESCENT_SEC = 0.7

LOCKOUT_TIP = "Finish the rep: return all the way to the start position before going again."
TEMPO_TIP = "Slow the way down. Take 1-2 seconds so your muscles, not momentum, do the work."


def count_reps(samples, top, start_below, rules):
    """
    samples: dicts with "t" (seconds) and "angle" (large at the start position).
    rules: list of (issue, tip, test), where test(frames) is True if the fault happened.
    """
    reps, history = [], []
    frames = []          # from the last start position to now
    active = ready = False
    low = high = 180.0

    def finish(locked):
        notes = [{"issue": i, "tip": t} for i, t, test in rules if test(frames)]
        low_at = min(range(len(frames)), key=lambda n: frames[n]["angle"])
        if frames[low_at]["t"] - frames[0]["t"] < MIN_DESCENT_SEC:
            notes.append({"issue": "too_fast", "tip": TEMPO_TIP})
        if not locked:
            notes.append({"issue": "incomplete_lockout", "tip": LOCKOUT_TIP})
        first = notes[0] if notes else {"issue": None, "tip": PRAISE[len(reps) % len(PRAISE)]}
        reps.append({
            "repIndex": len(reps),
            "isValid": not notes,
            "issue": first["issue"],
            "tip": first["tip"],
            "notes": notes,
            "startSec": round(frames[0]["t"], 2),
            "endSec": round(frames[-1]["t"], 2),
        })

    for sample in samples:
        history.append(sample["angle"])
        angle = float(np.mean(history[-SMOOTHING_WINDOW:]))
        sample = {**sample, "angle": angle}

        if not active:
            if angle > top:
                ready, frames = True, [sample]
            elif ready:
                frames.append(sample)
                if angle < start_below:
                    active, low, high = True, angle, angle
            continue

        frames.append(sample)
        if angle > top:
            finish(True)
            active, frames = False, [sample]
            continue

        if angle < low:
            low = high = angle
        high = max(high, angle)
        # Came up a good way, then went down again without finishing
        if high - low > 30 and high - angle > 20:
            # Split at the highest point, so the next rep keeps its full descent
            low_at = min(range(len(frames)), key=lambda n: frames[n]["angle"])
            peak = max(range(low_at, len(frames)), key=lambda n: frames[n]["angle"])
            rest = frames[peak:]
            frames = frames[:peak + 1]
            finish(False)
            frames = rest
            low = high = angle

    if active and high - low > 30:
        finish(False)
    return reps


def analyze_reps(video_path, exercise, measure, top, start_below, rules):
    """measure(landmarks, width, height) -> dict with "angle", or None to skip the frame."""
    fps, width, height, poses = detect_poses(video_path)
    samples = []
    for index, landmarks in enumerate(poses):
        if landmarks is None:
            continue
        data = measure(landmarks, width, height)
        if data is not None:
            samples.append({**data, "t": index / fps})

    reps = count_reps(samples, top, start_below, rules)
    valid = sum(1 for r in reps if r["isValid"])
    if not reps:
        summary = "No reps detected. Film side-on with your whole body in the frame."
    elif valid == len(reps):
        summary = "Outstanding set - every rep was clean. Keep it up!"
    else:
        summary = f"{valid} of {len(reps)} reps were clean. Fix one note at a time - you've got this."

    return {
        "type": "reps",
        "exercise": exercise,
        "totalReps": len(reps),
        "validReps": valid,
        "invalidReps": len(reps) - valid,
        "summary": summary,
        "feedback": reps,
    }