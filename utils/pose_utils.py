import numpy as np


def calculate_angle(a, b, c):
    """Angle in degrees at point b, formed by points a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else angle


def pick_visible_side(landmarks, mp_pose):
    """Pick the side whose joints MediaPipe sees more clearly."""
    names = ["SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE"]

    def visibility(side):
        return np.mean(
            [landmarks[getattr(mp_pose.PoseLandmark, f"{side}_{n}").value].visibility for n in names]
        )

    return "left" if visibility("LEFT") >= visibility("RIGHT") else "right"


def get_joint_positions(landmarks, mp_pose, side, width=1.0, height=1.0):
    """
    Pass the frame's width and height to get pixel coordinates, which give
    true angles. The defaults keep the old normalized (0-1) behaviour.
    """
    prefix = side.upper()

    def pos(name):
        point = landmarks[getattr(mp_pose.PoseLandmark, f"{prefix}_{name}").value]
        return (point.x * width, point.y * height)

    names = ["SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE", "EAR", "HEEL", "FOOT_INDEX"]
    return {n.lower(): pos(n) for n in names}