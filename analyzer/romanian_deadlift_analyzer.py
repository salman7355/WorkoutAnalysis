import numpy as np

from utils.form_utils import bottom, knee, neck, often
from utils.pose_utils import calculate_angle, get_joint_positions, pick_visible_side
from utils.rep_utils import analyze_reps, mp_pose


def _measure(landmarks, width, height):
    j = get_joint_positions(landmarks, mp_pose, pick_visible_side(landmarks, mp_pose), width, height)
    shin = np.linalg.norm(np.subtract(j["knee"], j["ankle"])) or 1.0
    return {
        "angle": calculate_angle(j["shoulder"], j["hip"], j["knee"]),
        "knee": knee(j),
        "elbow": calculate_angle(j["shoulder"], j["elbow"], j["wrist"]),
        "neck": neck(j),
        "drift": float(abs(j["wrist"][0] - j["ankle"][0]) / shin),
    }


RULES = [
    ("insufficient_hinge", "Push your hips further back, as far as you can with a flat back.",
     lambda f: bottom(f)["angle"] > 110),
    ("knees_bending_too_much", "Keep a soft bend and push your hips back, don't squat it.",
     lambda f: often(f, lambda s: s["knee"] < 130)),
    ("knees_locked", "Unlock your knees and keep a slight bend.",
     lambda f: often(f, lambda s: s["knee"] > 176, 0.6)),
    ("weight_drifting_forward", "Keep the weight close, sliding along your thighs and shins.",
     lambda f: often(f, lambda s: s["drift"] > 0.45)),
    ("arms_bending", "Let your arms hang straight; the pull comes from your hips.",
     lambda f: often(f, lambda s: s["elbow"] < 150)),
    ("neck_out_of_line", "Keep your neck in line with your spine; don't crane up or tuck hard.",
     lambda f: often(f, lambda s: s["neck"] < 140)),
]


def analyze_romanian_deadlift_video(video_path: str) -> dict:
    return analyze_reps(video_path, "romanian_deadlift", _measure, 160, 140, RULES)