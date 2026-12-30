from utils.form_utils import bottom, heel_lift, knee, lean, often
from utils.pose_utils import get_joint_positions, pick_visible_side
from utils.rep_utils import analyze_reps, mp_pose


def _measure(landmarks, width, height):
    j = get_joint_positions(landmarks, mp_pose, pick_visible_side(landmarks, mp_pose), width, height)
    return {"angle": knee(j), "lean": lean(j), "heel": heel_lift(j)}


def _hips_rise_first(frames):
    low = frames.index(bottom(frames))
    ascent = [s for s in frames[low:] if s["angle"] < 130]
    return often(ascent, lambda s: s["lean"] > frames[low]["lean"] + 12)


RULES = [
    ("insufficient_depth", "Squat deeper: hip crease at least level with your knees.",
     lambda f: bottom(f)["angle"] > 100),
    ("leaning_too_far_forward", "Keep your chest up and your torso more upright.",
     lambda f: often(f, lambda s: s["lean"] > 55)),
    ("hips_rising_first", "Drive your chest and hips up together out of the bottom.",
     _hips_rise_first),
    ("heels_lifting", "Keep your heels down and push through your whole foot.",
     lambda f: often(f, lambda s: s["heel"] - f[0]["heel"] > 0.2)),
]


def analyze_squat_video(video_path: str) -> dict:
    return analyze_reps(video_path, "squat", _measure, 160, 130, RULES)