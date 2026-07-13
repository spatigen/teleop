import json_numpy
import argparse
import requests
import logging
import numpy as np

from PIL import Image
from typing import Dict, Optional, Tuple

from teleop.ctrl.ctrl_ros import RosOperator
from teleop.ctrl.ctrl_policy import PiperPolicy
from teleop.ctrl.ctrl_piper import *
from teleop.util import *


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ping", action="store_true", help="", required=False)
    parser.add_argument("--test", action="store_true", help="", required=False)
    parser.add_argument(
        "--host",
        action="store",
        type=str,
        help="",
        default="localhost",
        required=True,
    )
    parser.add_argument(
        "--port",
        action="store",
        type=str,
        help="",
        default="8080",
        required=True,
    )
    parser.add_argument(
        "--seed",
        action="store",
        type=int,
        help="",
        default=8080,
        required=False,
    )
    parser.add_argument(
        "--camera_names",
        nargs="+",
        help="camera_names",
        default=["left", "right", "front", "back"],
        choices=["left", "right", "front", "back"],
        required=False,
    )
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

    parser.add_argument(
        "--puppet_arm_l_cmd_topic",
        action="store",
        type=str,
        help="puppet_arm_l_cmd_topic",
        default="/master/joint_left",
        required=False,
    )
    parser.add_argument(
        "--puppet_arm_r_cmd_topic",
        action="store",
        type=str,
        help="puppet_arm_r_cmd_topic",
        default="/master/joint_right",
        required=False,
    )
    parser.add_argument(
        "--puppet_arm_l_topic",
        action="store",
        type=str,
        help="puppet_arm_l_topic",
        default="/puppet/joint_left",
        required=False,
    )
    parser.add_argument(
        "--puppet_arm_r_topic",
        action="store",
        type=str,
        help="puppet_arm_r_topic",
        default="/puppet/joint_right",
        required=False,
    )

    parser.add_argument(
        "--puppet_eef_l_cmd_topic",
        action="store",
        type=str,
        help="puppet_arm_l_cmd_topic",
        default="/master/euler_left",
        required=False,
    )
    parser.add_argument(
        "--puppet_eef_r_cmd_topic",
        action="store",
        type=str,
        help="puppet_arm_r_cmd_topic",
        default="/master/euler_right",
        required=False,
    )
    parser.add_argument(
        "--puppet_eef_l_topic",
        action="store",
        type=str,
        help="puppet_arm_l_topic",
        default="/puppet/euler_left",
        required=False,
    )
    parser.add_argument(
        "--puppet_eef_r_topic",
        action="store",
        type=str,
        help="puppet_arm_r_topic",
        default="/puppet/euler_right",
        required=False,
    )

    parser.add_argument(
        "--arm_step_sizes",
        action="store",
        type=float,
        help="",
        default=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.2],
        required=False,
    )

    parser.add_argument(
        "--use_eef_ctrl",
        action="store_true",
        help="",
        default=False,
        required=False,
    )

    parser.add_argument(
        "--use_depth", action="store_true", help="", default=False, required=False
    )

    parser.add_argument(
        "--interpolate_action",
        action="store_true",
        help="",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="aggregate",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--lookahead",
        action="store",
        type=int,
        help="",
        default=0,
        required=False,
    )
    parser.add_argument(
        "--publish_rate",
        action="store",
        type=int,
        help="",
        default=30,
        required=False,
    )
    parser.add_argument(
        "--max_publish_step",
        action="store",
        type=int,
        help="",
        default=3000,
        required=False,
    )
    parser.add_argument(
        "--num_flow_step",
        action="store",
        type=int,
        help="",
        default=8,
        required=False,
    )
    parser.add_argument(
        "--chunk_size",
        action="store",
        type=int,
        help="",
        default=30,
        required=False,
    )
    parser.add_argument(
        "--state_dim",
        action="store",
        type=int,
        help="",
        default=14,
        required=False,
    )
    parser.add_argument(
        "--instruction",
        action="store",
        type=str,
        help="",
        default="pick up whatever you like",
        required=False,
    )
    args = parser.parse_args()
    if not args.test and args.ping:
        raise ValueError("PiperPolicy inference mode cannot run ping.")
    return args


def test(args, num_steps=8):
    top_rgb = np.array(Image.open("assets/molmoact2/sample_top_rgb.png").convert("RGB"))
    left_rgb = np.array(
        Image.open("assets/molmoact2/sample_left_rgb.png").convert("RGB")
    )
    right_rgb = np.array(
        Image.open("assets/molmoact2/sample_right_rgb.png").convert("RGB")
    )
    instruction = "Pick up the banana with the left hand, hand it to the right, and place it in the green cup."
    robot_state = np.array(
        [
            -0.0057,
            -0.031,
            -0.0122,
            -0.032,
            0.0099,
            0.0179,
            -0.0,
            0.0616,
            0.0021,
            0.0475,
            -0.1013,
            0.1097,
            0.0872,
            -0.0,
        ],
        dtype=np.float32,
    )
    data = {
        "cameras": {"top_cam": top_rgb, "left_cam": left_rgb, "right_cam": right_rgb},
        "instruction": instruction,
        "num_steps": num_steps,
        "state": robot_state,
    }

    policy = PiperPolicy(host=args.host, port=args.port)
    if args.ping:
        response = policy.infer(args, data=data, ping=True)
        print(f"{json_numpy.loads(response.content)}")
        return

    response = policy.infer(args, data=data, ping=False)
    response = json_numpy.loads(response.content)

    dt_ms = response["dt_ms"]
    actions = response["actions"]
    print(f"Actions: {actions} {actions.shape}\nTime delta (ms): {dt_ms}")


def main(args):
    set_seed(args.seed)
    ros_operator = RosOperator(args)

    policy = PiperPolicy(host=args.host, port=args.port)

    joint_ctrl(args, ros_operator, policy)
    # euler_ctrl(args, ros_operator, policy)


if __name__ == "__main__":
    args = parse_arguments()
    if args.test:
        test(args)
    else:
        main(args)
    # python -m teleop.ctrl.ctrl_client --host 10.2.152.17 --port 8202 --test
    # python -m teleop.ctrl.ctrl_client --host 10.2.152.17 --port 8202 --test --ping
    # python -m teleop.ctrl.ctrl_client --host 10.2.152.17 --port 8202 --instruction "Pick up the banana with the left hand, hand it to the right, and place it in the blue cup."
    # python -m teleop.ctrl.ctrl_client --host 10.2.152.17 --port 8202 --instruction "Pick up the banana with the left hand, hand it to the right, and place it in the blue cup." --camera_names left right back
