"""Runs MediaPipe once per video; the analyzer and annotator share the result."""
import os
from functools import lru_cache

import cv2
import mediapipe as mp

POSE_MAX_SIDE = 640  # detection runs on a smaller copy; landmarks are 0-1, so nothing shifts


@lru_cache(maxsize=1)
def _detect(video_path, _mtime, _size):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    poses, width, height = [], 0, 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            height, width = frame.shape[:2]
            ratio = POSE_MAX_SIDE / max(height, width)
            if ratio < 1:
                frame = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            poses.append(results.pose_landmarks.landmark if results.pose_landmarks else None)
    finally:
        cap.release()
        pose.close()

    return fps, width, height, poses


def detect_poses(video_path):
    """Returns (fps, width, height, landmarks_per_frame)."""
    info = os.stat(video_path)
    return _detect(video_path, info.st_mtime_ns, info.st_size)