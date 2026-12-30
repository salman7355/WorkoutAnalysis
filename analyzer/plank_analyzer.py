import mediapipe as mp
import numpy as np

from utils.form_utils import hip_offset, knee, neck
from utils.pose_utils import calculate_angle, pick_visible_side, get_joint_positions
from utils.video_utils import detect_poses

mp_pose = mp.solutions.pose

ALIGNMENT_ANGLE_THRESHOLD = 160  # shoulder-hip-ankle; 180 = straight
MAX_BODY_SLOPE = 35              # shoulder-ankle line, degrees from horizontal
MIN_ISSUE_DURATION_SEC = 1.5

TIPS = {
    "hips_sagging": "Your hips are dropping. Squeeze your glutes and brace your core.",
    "hips_too_high": "Lower your hips until your body is one straight line.",
    "knees_bent": "Straighten your legs and push back through your heels.",
    "head_dropping": "Keep your neck in line with your back; look at the floor just ahead.",
    "shoulders_not_over_elbows": "Stack your shoulders directly over your elbows (or wrists).",
}


def analyze_plank_video(video_path: str) -> dict:
    fps, width, height, poses = detect_poses(video_path)

    # One entry per frame: set of faults (empty = good), or None = not planking
    states = []

    for landmarks in poses:
        if landmarks is None:
            states.append(None)
            continue

        side = pick_visible_side(landmarks, mp_pose)
        joints = get_joint_positions(landmarks, mp_pose, side, width, height)

        dx = abs(joints["ankle"][0] - joints["shoulder"][0])
        dy = abs(joints["ankle"][1] - joints["shoulder"][1])
        if np.degrees(np.arctan2(dy, dx)) > MAX_BODY_SLOPE:
            states.append(None)  # standing, getting into position, etc.
            continue

        faults = set()
        if calculate_angle(joints["shoulder"], joints["hip"], joints["ankle"]) < ALIGNMENT_ANGLE_THRESHOLD:
            faults.add("hips_sagging" if hip_offset(joints) > 0 else "hips_too_high")
        if knee(joints) < 155:
            faults.add("knees_bent")
        if neck(joints) < 140:
            faults.add("head_dropping")
        upper_arm = np.linalg.norm(np.subtract(joints["shoulder"], joints["elbow"]))
        if abs(joints["shoulder"][0] - joints["elbow"][0]) > 0.4 * upper_arm:
            faults.add("shoulders_not_over_elbows")
        states.append(faults)

    held = sum(1 for s in states if s is not None)
    if held == 0:
        raise ValueError("No plank position detected in video")
    aligned = sum(1 for s in states if s is not None and not s)

    score = round(aligned / held * 100, 1)
    if score >= 90:
        summary = "Rock solid plank! Keep holding that standard."
    elif score >= 60:
        summary = "Good effort. Clean up the notes below and you'll nail it."
    else:
        summary = "Nice work showing up. Try shorter holds with perfect form first."

    return {
        "type": "hold",
        "exercise": "plank",
        "totalHoldSeconds": round(held / fps, 1),
        "alignedSeconds": round(aligned / fps, 1),
        "misalignedSeconds": round((held - aligned) / fps, 1),
        "formScorePercent": score,
        "summary": summary,
        "issues": _extract_issue_segments(states, fps),
    }


def _extract_issue_segments(states: list, fps: float) -> list:
    """For each fault, merge consecutive frames and drop very short runs."""
    segments = []
    for issue, tip in TIPS.items():
        start = None
        for i, state in enumerate(states + [None]):
            present = state is not None and issue in state
            if present and start is None:
                start = i
            elif not present and start is not None:
                if (i - start) / fps >= MIN_ISSUE_DURATION_SEC:
                    segments.append({
                        "startSec": round(start / fps, 1),
                        "endSec": round(i / fps, 1),
                        "issue": issue,
                        "tip": tip,
                    })
                start = None
    return sorted(segments, key=lambda s: s["startSec"])