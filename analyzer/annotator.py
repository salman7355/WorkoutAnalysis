"""Draws the skeleton, the main angle and the feedback onto the analyzed video."""
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import mediapipe as mp

from utils.pose_utils import calculate_angle, get_joint_positions, pick_visible_side
from utils.video_utils import detect_poses

mp_pose = mp.solutions.pose

MAX_SIDE = 960
GREEN, RED, WHITE = (80, 220, 80), (60, 60, 240), (255, 255, 255)
BONES = [("ear", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
         ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot_index")]
# The angle shown on screen: (point, vertex, point)
MAIN_ANGLE = {
    "push_up": ("shoulder", "elbow", "wrist"),
    "pike_push_up": ("shoulder", "elbow", "wrist"),
    "squat": ("hip", "knee", "ankle"),
    "bulgarian_split_squat": ("hip", "knee", "ankle"),
    "romanian_deadlift": ("shoulder", "hip", "knee"),
    "plank": ("shoulder", "hip", "ankle"),
}


def _text(frame, text, x, y, scale, color):
    thick = max(1, int(scale * 2))
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _paragraph(frame, text, y, scale, color):
    """Word-wraps text to the frame width and returns the next free y."""
    line = ""
    step = int(34 * scale) + 6
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > frame.shape[1] - 30:
            _text(frame, line, 15, y, scale, color)
            y, line = y + step, word
        else:
            line = candidate
    _text(frame, line, 15, y, scale, color)
    return y + step


def _draw_overlay(frame, result, timestamp, scale):
    """Draws the text panel. Returns True if a fault is active right now."""
    y = int(40 * scale) + 10
    if result["type"] == "hold":
        active = [s for s in result["issues"] if s["startSec"] <= timestamp <= s["endSec"]]
        y = _paragraph(frame, f"Plank  {timestamp:.1f}s", y, scale, WHITE)
        for s in active:
            y = _paragraph(frame, s["tip"], y, scale * 0.8, RED)
        return bool(active)

    done = [r for r in result["feedback"] if r["endSec"] <= timestamp]
    valid = sum(r["isValid"] for r in done)
    y = _paragraph(frame, f"Reps {len(done)}   Clean {valid}", y, scale, WHITE)
    if not done:
        return False

    last = done[-1]
    if last["isValid"]:
        _paragraph(frame, last["tip"], y, scale * 0.8, GREEN)
    else:
        for note in last["notes"][:3]:
            y = _paragraph(frame, "- " + note["tip"], y, scale * 0.8, RED)
    return not last["isValid"]


def _draw_skeleton(frame, landmarks, exercise, color, scale):
    height, width = frame.shape[:2]
    visible = pick_visible_side(landmarks, mp_pose)
    # The split squat needs both legs on screen
    sides = ("left", "right") if exercise == "bulgarian_split_squat" else (visible,)

    for side in sides:
        joints = get_joint_positions(landmarks, mp_pose, side, width, height)
        points = {k: (int(x), int(y)) for k, (x, y) in joints.items()}
        for a, b in BONES:
            cv2.line(frame, points[a], points[b], color, max(2, int(4 * scale)), cv2.LINE_AA)
        for p in points.values():
            cv2.circle(frame, p, max(3, int(6 * scale)), WHITE, -1, cv2.LINE_AA)

        a, b, c = MAIN_ANGLE[exercise]
        angle = calculate_angle(joints[a], joints[b], joints[c])
        _text(frame, f"{angle:.0f}", points[b][0] + 10, points[b][1], scale * 0.8, WHITE)


def annotate_video(video_path: str, result: dict) -> str:
    """Returns the path of a new H.264 MP4. The caller deletes it."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps, _, _, poses = detect_poses(video_path)  # cached from the analysis step

    fd, raw_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    writer, size, index, scale, timestamp = None, None, 0, 1.0, 0.0
    last_frame = None

    while True:
        success, frame = cap.read()
        if not success:
            break
        timestamp = index / fps
        index += 1

        if size is None:
            height, width = frame.shape[:2]
            ratio = min(1.0, MAX_SIDE / max(height, width))
            size = (int(width * ratio) // 2 * 2, int(height * ratio) // 2 * 2)  # H.264 needs even sizes
            scale = max(0.5, min(size) / 720)
            writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

        frame = cv2.resize(frame, size)
        landmarks = poses[index - 1] if index <= len(poses) else None
        last_frame = frame.copy()
        bad = _draw_overlay(frame, result, timestamp, scale)
        if landmarks is not None:
            _draw_skeleton(frame, landmarks, result["exercise"],
                           RED if bad else GREEN, scale)
        writer.write(frame)

    cap.release()
    if writer is None:
        os.remove(raw_path)
        raise ValueError("Video has no frames")

    # Closing card with the summary, 3 seconds
    card = (last_frame * 0.3).astype("uint8")
    _paragraph(card, result.get("summary", ""), size[1] // 2, scale, WHITE)
    for _ in range(int(fps * 3)):
        writer.write(card)
    writer.release()

    out_path = raw_path.replace(".mp4", "_annotated.mp4")
    try:
        # OpenCV's codec doesn't play in browsers, so re-encode to H.264
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", raw_path, "-c:v", "libx264", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", out_path],
            check=True, capture_output=True,
        )
    finally:
        os.remove(raw_path)
    return out_path