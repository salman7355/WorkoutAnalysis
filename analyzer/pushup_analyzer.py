import numpy as np

from utils.form_utils import bottom, hip_offset, knee, neck, often
from utils.pose_utils import calculate_angle, get_joint_positions, pick_visible_side
from utils.rep_utils import analyze_reps, mp_pose


def _measure(landmarks, width, height):
    j = get_joint_positions(landmarks, mp_pose, pick_visible_side(landmarks, mp_pose), width, height)
    body = np.linalg.norm(np.subtract(j["shoulder"], j["ankle"])) or 1.0
    return {
        "angle": calculate_angle(j["shoulder"], j["elbow"], j["wrist"]),
        "sag": hip_offset(j) / body,
        "flare": calculate_angle(j["hip"], j["shoulder"], j["elbow"]),
        "knee": knee(j),
        "neck": neck(j),
    }


RULES = [
    ("insufficient_depth", "Lower your chest closer to the floor.",
     lambda f: bottom(f)["angle"] > 100),
    ("hips_sagging", "Your hips are dropping. Squeeze your glutes and brace your core.",
     lambda f: often(f, lambda s: s["sag"] > 0.07)),
    ("hips_too_high", "Lower your hips into one straight line from shoulders to ankles.",
     lambda f: often(f, lambda s: s["sag"] < -0.09)),
    ("elbow_flare", "Keep your elbows about 45 degrees from your body to protect your shoulders.",
     lambda f: often(f, lambda s: s["flare"] > 80)),
    ("knees_bent", "Keep your legs straight and your knees off the floor.",
     lambda f: often(f, lambda s: s["knee"] < 150)),
    ("head_dropping", "Keep your neck in line with your back; look slightly ahead of your hands.",
     lambda f: often(f, lambda s: s["neck"] < 140)),
]


def analyze_pushup_video(video_path: str) -> dict:
    return analyze_reps(video_path, "push_up", _measure, 155, 130, RULES)