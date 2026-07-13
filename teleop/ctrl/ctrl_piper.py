import os
import sys
import time
import rospy
import logging
import numpy as np


def read_frame(args, ros_operator, echo=True):
    rate = rospy.Rate(args.publish_rate)
    while True and not rospy.is_shutdown():
        result = (
            ros_operator.read_frame()
        )  # (image_dict, depth_dict, puppet_arm_l, puppet_arm_r)
        if not result:
            if echo:
                logging.warning("syn fail")
                echo = False
            rate.sleep()
            continue
        echo = True
        return {
            "image_dict": result[0],
            "depth_dict": result[1],
            "puppet_arm_l": result[2],
            "puppet_arm_r": result[3],
        }


def joint_ctrl(args, ros_operator, policy):
    left0 = [
        -0.00133514404296875,
        0.00209808349609375,
        0.01583099365234375,
        -0.032616615295410156,
        -0.00286102294921875,
        0.00095367431640625,
        3.557830810546875,
    ]
    left1 = [
        -0.00133514404296875,
        0.00209808349609375,
        0.01583099365234375,
        -0.032616615295410156,
        -0.00286102294921875,
        0.00095367431640625,
        -0.3393220901489258,
    ]
    right0 = [
        -0.00133514404296875,
        0.00438690185546875,
        0.034523963928222656,
        -0.053597450256347656,
        -0.00476837158203125,
        -0.00209808349609375,
        3.557830810546875,
    ]
    right1 = [
        -0.00133514404296875,
        0.00247955322265625,
        0.01583099365234375,
        -0.032616615295410156,
        -0.00286102294921875,
        0.00095367431640625,
        -0.3397035598754883,
    ]

    print("Publish to /master/left & /master/right")
    ros_operator.puppet_arm_publish_continuous(left0, right0)
    input("Enter any key to continue ...")
    ros_operator.puppet_arm_publish_continuous(left1, right1)

    action = None
    while True and not rospy.is_shutdown():
        t = max_t = 0  # timestep per episode
        rate = rospy.Rate(args.publish_rate)
        if args.aggregate:
            all_time_actions = np.zeros(
                [
                    args.max_publish_step,
                    args.max_publish_step + args.chunk_size,
                    args.state_dim,
                ]
            )
        while t < args.max_publish_step and not rospy.is_shutdown():
            if t >= max_t:
                pre_action = action
                obs_state = read_frame(args, ros_operator)
                outputs = policy.infer(args, pre_action=pre_action, **obs_state)
                out_action = outputs["actions"]
                if out_action is not None:
                    max_t = t + args.lookahead
                    if args.aggregate:
                        all_time_actions[[t], t : t + args.chunk_size] = out_action
            if args.aggregate:
                actions_for_this_step = all_time_actions[:, t]
                actions_populated = np.all(actions_for_this_step != 0, axis=1)
                actions_for_this_step = actions_for_this_step[actions_populated]
                k = 0.01
                exp_weights = np.exp(-k * np.arange(len(actions_for_this_step)))
                exp_weights = exp_weights / exp_weights.sum()
                exp_weights = exp_weights[:, np.newaxis]
                raw_action = (actions_for_this_step * exp_weights).sum(
                    axis=0, keepdims=True
                )
            else:
                if args.lookahead != 0:
                    raw_action = out_action[:, t % args.lookahead]
                else:
                    raw_action = out_action[:, t % args.chunk_size]
            action = policy.post_process(raw_action[0])
            action_l, action_r = action[:7], action[7:14]
            # ros_operator.puppet_arm_publish(action_l, action_r)
            ros_operator.puppet_arm_publish_continuous(action_l, action_r)
            rate.sleep()
            t += 1


def euler_ctrl(args, ros_operator, policy):
    left0 = [
        0.056321,
        -6.7e-05,
        0.213145,
        -0.36299357782978064,
        1.4797250464258325,
        -0.36555921183021234,
        0.0793,
    ]
    left1 = [
        0.056321,
        -6.7e-05,
        0.213145,
        -0.36299357782978064,
        1.4797250464258325,
        -0.36555921183021234,
        0.0007,
    ]

    right0 = [
        0.05646,
        -0.0001,
        0.213058,
        -0.5689424295651115,
        1.471539452233979,
        -0.5729741401372185,
        0.0798,
    ]
    right1 = [
        0.05646,
        -0.0001,
        0.213058,
        -0.5689424295651115,
        1.471539452233979,
        -0.5729741401372185,
        0.0007,
    ]

    print("Publish to /master/left & /master/right")
    ros_operator.puppet_eef_publish_linear(left0, right0)
    input("Enter any key to continue ...")
    ros_operator.puppet_eef_publish_linear(left1, right1)
