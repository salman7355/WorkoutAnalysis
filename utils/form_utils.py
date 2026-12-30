"""Measurements and messages shared by all analyzers."""
import numpy as np

from .pose_utils import calculate_angle

PRAISE = [
    "Perfect rep! Keep that energy.",
    "Clean form - you're getting stronger.",
    "That's how it's done. Stay focused!",
    "Great control. One more like that!",
]


def lean(j):
    """Torso angle from vertical, degrees."""
    dx = j["shoulder"][0] - j["hip"][0]
    dy = j["hip"][1] - j["shoulder"][1]
    return float(np.degrees(np.arctan2(abs(dx), dy)))


def hip_offset(j):
    """How far the hips are below (+) or above (-) the shoulder-ankle line."""
    (sx, sy), (hx, hy), (ax, ay) = j["shoulder"], j["hip"], j["ankle"]
    if abs(ax - sx) < 1e-6:
        return 0.0
    return float(hy - (sy + (ay - sy) * (hx - sx) / (ax - sx)))


def neck(j):
    return calculate_angle(j["ear"], j["shoulder"], j["hip"])


def knee(j):
    return calculate_angle(j["hip"], j["knee"], j["ankle"])


def heel_lift(j):
    """Heel height above the toes, relative to foot length."""
    length = np.linalg.norm(np.subtract(j["foot_index"], j["heel"])) or 1.0
    return float((j["foot_index"][1] - j["heel"][1]) / length)


def often(frames, test, share=0.25):
    """True if the fault shows in enough frames, so one noisy frame is ignored."""
    return sum(1 for f in frames if test(f)) >= max(2, share * len(frames))


def bottom(frames):
    return min(frames, key=lambda f: f["angle"])