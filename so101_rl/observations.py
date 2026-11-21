import numpy as np


def relative_observation(
    joints: np.ndarray, pinch: np.ndarray, cube: np.ndarray, bowl_target: np.ndarray,
) -> np.ndarray:
    """Pack six joint angles in radians and two world-frame offsets in metres."""
    return np.concatenate((joints, cube - pinch, bowl_target - cube), dtype=np.float32)
