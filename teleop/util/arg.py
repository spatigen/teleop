import argparse
import traceback
import numpy as np
from functools import cache


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", action="store", type=str, help=".", default="./data", required=False
    )
    parser.add_argument(
        "--task",
        action="store",
        type=str,
        help="task name.",
        default="aloha_mobile_dummy",
        required=False,
    )
    parser.add_argument(
        "--episode_max",
        action="store",
        type=int,
        help="max num of episodes.",
        default=1,
        required=True,
    )
    parser.add_argument(
        "--episode_idx",
        action="store",
        type=int,
        help="index of an episode.",
        default=0,
        required=True,
    )
    parser.add_argument(
        "--ts_max",
        action="store",
        type=int,
        help="max num of timesteps.",
        default=500,
        required=False,
    )
    parser.add_argument(
        "--height",
        action="store",
        type=int,
        help="image height.",
        default=480,
        required=False,
    )
    parser.add_argument(
        "--width",
        action="store",
        type=int,
        help="image width.",
        default=640,
        required=False,
    )
    parser.add_argument(
        "--dheight",
        action="store",
        type=int,
        help="depth image height.",
        default=400,
        required=False,
    )
    parser.add_argument(
        "--dwidth",
        action="store",
        type=int,
        help="depth image width.",
        default=640,
        required=False,
    )
    parser.add_argument(
        "--chunk_size",
        action="store",
        type=int,
        help="timesteps to save.",
        default=128,
        required=False,
    )
    parser.add_argument(
        "--camera_names",
        action="store",
        type=str,
        help="camera_names",
        default=["left", "right", "front", "back"],
        required=False,
    )

    #  topic name of color image
    parser.add_argument(
        "--image_l_topic",
        action="store",
        type=str,
        help="image_l_topic",
        default="/camera_l/color/image_raw",
        required=False,
    )
    parser.add_argument(
        "--image_r_topic",
        action="store",
        type=str,
        help="image_r_topic",
        default="/camera_r/color/image_raw",
        required=False,
    )
    parser.add_argument(
        "--image_f_topic",
        action="store",
        type=str,
        help="image_f_topic",
        default="/camera_f/color/image_raw",
        required=False,
    )
    parser.add_argument(
        "--image_b_topic",
        action="store",
        type=str,
        help="image_b_topic",
        default="/camera_b/color/image_raw",
        required=False,
    )

    # topic name of depth image
    parser.add_argument(
        "--depth_l_topic",
        action="store",
        type=str,
        help="depth_l_topic",
        default="/camera_l/depth/image_raw",
        required=False,
    )
    parser.add_argument(
        "--depth_r_topic",
        action="store",
        type=str,
        help="depth_r_topic",
        default="/camera_r/depth/image_raw",
        required=False,
    )
    parser.add_argument(
        "--depth_f_topic",
        action="store",
        type=str,
        help="depth_f_topic",
        default="/camera_f/depth/image_raw",
        required=False,
    )
    parser.add_argument(
        "--depth_b_topic",
        action="store",
        type=str,
        help="depth_b_topic",
        default="/camera_b/depth/image_raw",
        required=False,
    )

    # topic name of arm
    parser.add_argument(
        "--master_arm_l_topic",
        action="store",
        type=str,
        help="master_arm_l_topic",
        default="/puppet/joint_left",
        required=False,
    )
    parser.add_argument(
        "--master_arm_r_topic",
        action="store",
        type=str,
        help="master_arm_r_topic",
        default="/puppet/joint_right",
        required=False,
    )
    parser.add_argument(
        "--master_eef_l_topic",
        action="store",
        type=str,
        help="master_eef_l_topic",
        default="/puppet/euler_left",
        required=False,
    )
    parser.add_argument(
        "--master_eef_r_topic",
        action="store",
        type=str,
        help="master_eef_r_topic",
        default="/puppet/euler_right",
        required=False,
    )

    # async threads for image, depth, robot
    parser.add_argument(
        "--sync",
        action="store",
        type=bool,
        help="synchronous writers",
        default=False,
        required=False,
    )

    # collect depth image
    parser.add_argument(
        "--raw",
        action="store",
        type=bool,
        help="save raw data",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--online",
        action="store",
        type=bool,
        help="online matching",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--compress",
        action="store",
        type=int,
        help="compress pixel images via cv2 (quality)",
        default=-1,
        required=False,
    )
    parser.add_argument(
        "--use_depth",
        action="store",
        type=bool,
        help="record depth image",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--depth_as_reference",
        action="store",
        type=bool,
        help="depth image as reference",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--fps", action="store", type=int, help="fps", default=30, required=False
    )

    args = parser.parse_args()
    return args
