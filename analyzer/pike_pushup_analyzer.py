import numpy as np

from utils.form_utils import bottom, knee, often
from utils.pose_utils import calculate_angle, get_joint_positions, pick_visible_side
from utils.rep_utils import analyze_reps, mp_pose


def _measure(landmarks, width, height):
    j = get_joint_positions(landmarks, mp_pose, pick_visible_side(landmarks, mp_pose), width, height)
    if j["wrist"][1] <= j["hip"][1]:
        return None  # standing: hands are not on the floor
    facing = 1 if j["wrist"][0] >= j["hip"][0] else -1
    forearm = np.linalg.norm(np.subtract(j["elbow"], j["wrist"])) or 1.0
    return {
        "angle": calculate_angle(j["shoulder"], j["elbow"], j["wrist"]),
        "hip": calculate_angle(j["shoulder"], j["hip"], j["knee"]),
        "knee": knee(j),
        # How far the head is in front of the hands, in forearm lengths
        "head_forward": float((j["ear"][0] - j["wrist"][0]) * facing / forearm),
    }


RULES = [
    ("insufficient_depth", "Lower the top of your head closer to the floor.",
     lambda f: bottom(f)["angle"] > 95),
    ("head_not_forward",
     "You're dropping straight down. Send your head forward, in front of your hands, "
     "so head and hands make a triangle and your shoulders take the load.",
     lambda f: bottom(f)["head_forward"] < 0.15),
    ("hips_too_low", "Keep your hips high in an inverted V, or it turns into a normal push-up.",
     lambda f: often(f, lambda s: s["hip"] > 120)),
    ("knees_bent", "Straighten your legs as far as your hamstrings allow.",
     lambda f: often(f, lambda s: s["knee"] < 145)),
]


def analyze_pike_pushup_video(video_path: str) -> dict:
    return analyze_reps(video_path, "pike_push_up", _measure, 150, 125, RULES)