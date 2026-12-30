import numpy as np

from utils.form_utils import bottom, heel_lift, knee, lean, often
from utils.pose_utils import get_joint_positions
from utils.rep_utils import analyze_reps, mp_pose


def _measure(landmarks, width, height):
    left, right = (
        get_joint_positions(landmarks, mp_pose, s, width, height) for s in ("left", "right")
    )
    # The front foot is the lower one (image y grows downward)
    front, rear = (left, right) if left["ankle"][1] > right["ankle"][1] else (right, left)
    shin = np.linalg.norm(np.subtract(front["knee"], front["ankle"]))
    if front["ankle"][1] - rear["ankle"][1] < 0.3 * shin:
        return None  # rear foot isn't raised yet
    return {"angle": knee(front), "lean": lean(front), "heel": heel_lift(front)}


RULES = [
    ("insufficient_depth", "Lower until your front thigh is close to parallel with the floor.",
     lambda f: bottom(f)["angle"] > 100),
    ("leaning_too_far_forward", "Keep your chest up. A slight forward lean is enough.",
     lambda f: often(f, lambda s: s["lean"] > 45)),
    ("front_heel_lifting",
     "Keep your front heel down. If it lifts, move your front foot further from the bench.",
     lambda f: often(f, lambda s: s["heel"] - f[0]["heel"] > 0.2)),
]


def analyze_bulgarian_split_squat_video(video_path: str) -> dict:
    return analyze_reps(video_path, "bulgarian_split_squat", _measure, 150, 135, RULES)