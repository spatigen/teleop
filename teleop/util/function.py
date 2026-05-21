import torch
import random
import argparse
import traceback
import numpy as np
from functools import cache


def set_seed(seed) -> None:
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stamped_pose_to_array(pose):
    pos = pose.pose.position
    ori = pose.pose.orientation
    return np.array([pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w])


def array_to_stamped_pose(pose, array):
    pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw, pose.gripper = array[:7]
