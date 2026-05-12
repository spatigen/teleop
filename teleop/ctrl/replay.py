# coding=utf-8
import os
import cv2
import h5py
import rospy
import logging
import argparse
import numpy as np

from cv_bridge import CvBridge
from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import Twist

logger = logging.getLogger(__name__)

try:
    from piper_msgs.msg import PosCmd
except Exception as e:
    logger.info(f"{e}")


def array_to_stamped_pose(ee, array):
    ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw, ee.gripper = array[:7]


def load_hdf5(root, episode):
    dataset_path = f"{root}/{episode}"
    if not os.path.isfile(dataset_path):
        print(f"Dataset does not exist at \n{dataset_path}\n")
        exit()

    with h5py.File(dataset_path, "r") as root:
        compressed = root.attrs.get("compress", False)
        qpos = np.concatenate(
            (root["/act/qpos/left/raw"], root["/act/qpos/right/raw"]), axis=1
        )  # (L, 2H)
        epos = np.concatenate(
            (root["/act/epos/left/raw"], root["/act/epos/right/raw"]), axis=1
        )  # (L, 2H)
        lens_dict, image_dict = dict(), dict()
        for cam_name in root[f"/obs/image/"].keys():
            image_dict[cam_name] = root[f"/obs/image/{cam_name}/raw"][()]
            lens_dict[cam_name] = root[f"/obs/image/{cam_name}/len"][()]

    if compressed:
        for _, cam_name in enumerate(image_dict.keys()):
            start_id, image_list, len_list = 0, [], lens_dict[cam_name]
            for frame_id, l in enumerate(len_list):
                compressed = image_dict[cam_name][start_id : start_id + l]
                image = cv2.imdecode(compressed, 1)
                image_list.append(image)
                start_id += l
            image_dict[cam_name] = image_list
    return qpos, epos, image_dict


def euler_ctrl(args):
    rospy.init_node("replay_node")
    bridge = CvBridge()
    img_left_publisher = rospy.Publisher(args.img_left_topic, Image, queue_size=10)
    img_right_publisher = rospy.Publisher(args.img_right_topic, Image, queue_size=10)

    master_pose_left_publisher = rospy.Publisher(
        args.master_eef_l_topic, PosCmd, queue_size=10
    )
    master_pose_right_publisher = rospy.Publisher(
        args.master_eef_r_topic, PosCmd, queue_size=10
    )

    origin_left = [
        0.05554,
        -0.000334,
        0.216598,
        -0.15634659439365203,
        1.4796726865482726,
        -0.16280431262603104,
        0.0792,
    ]
    origin_right = [
        0.056562,
        0.002487,
        0.203255,
        -2.582633507346089,
        1.5429234186405472,
        -2.5317746129429746,
        0.0792,
    ]

    ee_state_msg = PosCmd()

    rate = rospy.Rate(args.frame_rate)

    qposs, eposs, image_dicts = load_hdf5(
        os.path.join(args.root, args.task), args.episode
    )
    actions = eposs

    if args.only_pub_master:
        last_action = origin_left + origin_right
        rate = rospy.Rate(100)
        for action in actions:
            if rospy.is_shutdown():
                break

            new_actions = np.linspace(last_action, action, 20)  # 插值
            last_action = action
            for act in new_actions:
                print(np.round(act[:7], 4))
                cur_timestamp = rospy.Time.now()

                array_to_stamped_pose(ee_state_msg, act[:7])
                master_pose_left_publisher.publish(ee_state_msg)

                array_to_stamped_pose(ee_state_msg, act[7:])
                master_pose_right_publisher.publish(ee_state_msg)

                if rospy.is_shutdown():
                    break
                rate.sleep()

    else:
        i = 0
        while not rospy.is_shutdown() and i < len(actions):
            print(
                "left: ",
                np.round(actions[i][:7], 4),
                " right: ",
                np.round(actions[i][7:], 4),
            )

            cam_names = [k for k in image_dicts.keys()]

            image1 = image_dicts[cam_names[0]][i]
            image1 = image1[:, :, [2, 1, 0]]  # swap B and R channel

            image2 = image_dicts[cam_names[1]][i]
            image2 = image2[:, :, [2, 1, 0]]  # swap B and R channel

            act = actions[i]

            array_to_stamped_pose(ee_state_msg, act[:7])
            master_pose_left_publisher.publish(ee_state_msg)

            array_to_stamped_pose(ee_state_msg, act[7:])
            master_pose_right_publisher.publish(ee_state_msg)

            img_left_publisher.publish(bridge.cv2_to_imgmsg(image1, "bgr8"))
            img_right_publisher.publish(bridge.cv2_to_imgmsg(image2, "bgr8"))

            i += 1
            rate.sleep()


def joint_ctrl(args):
    rospy.init_node("replay_node")
    bridge = CvBridge()
    img_left_publisher = rospy.Publisher(args.img_left_topic, Image, queue_size=10)
    img_right_publisher = rospy.Publisher(args.img_right_topic, Image, queue_size=10)

    master_arm_left_publisher = rospy.Publisher(
        args.master_arm_l_topic, JointState, queue_size=10
    )
    master_arm_right_publisher = rospy.Publisher(
        args.master_arm_r_topic, JointState, queue_size=10
    )

    origin_left = [-0.0057, -0.031, -0.0122, -0.032, 0.0099, 0.0179, 0.2279]
    origin_right = [0.0616, 0.0021, 0.0475, -0.1013, 0.1097, 0.0872, 0.2279]

    joint_state_msg = JointState()
    joint_state_msg.header = Header()
    joint_state_msg.name = [
        "joint0",
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    ]  # joint names

    rate = rospy.Rate(args.frame_rate)

    qposs, eposs, image_dicts = load_hdf5(
        os.path.join(args.root, args.task), args.episode
    )
    actions = qposs

    if args.only_pub_master:
        last_action = origin_left + origin_right
        rate = rospy.Rate(100)
        for action in actions:
            if rospy.is_shutdown():
                break

            new_actions = np.linspace(last_action, action, 20)  # interpolation
            last_action = action
            for act in new_actions:
                print(np.round(act[:7], 4))
                cur_timestamp = rospy.Time.now()
                joint_state_msg.header.stamp = cur_timestamp

                joint_state_msg.position = act[:7]
                master_arm_left_publisher.publish(joint_state_msg)

                joint_state_msg.position = act[7:]
                master_arm_right_publisher.publish(joint_state_msg)

                if rospy.is_shutdown():
                    break
                rate.sleep()

    else:
        i = 0
        while not rospy.is_shutdown() and i < len(actions):
            print(
                "left: ",
                np.round(actions[i][:7], 4),
                " right: ",
                np.round(actions[i][7:], 4),
            )

            cam_names = [k for k in image_dicts.keys()]

            image1 = image_dicts[cam_names[0]][i]
            image1 = image1[:, :, [2, 1, 0]]  # swap B and R channel

            image2 = image_dicts[cam_names[1]][i]
            image2 = image2[:, :, [2, 1, 0]]  # swap B and R channel

            cur_timestamp = rospy.Time.now()

            joint_state_msg.header.stamp = cur_timestamp
            joint_state_msg.position = actions[i][:7]
            master_arm_left_publisher.publish(joint_state_msg)

            joint_state_msg.position = actions[i][7:]
            master_arm_right_publisher.publish(joint_state_msg)

            img_left_publisher.publish(bridge.cv2_to_imgmsg(image1, "bgr8"))
            img_right_publisher.publish(bridge.cv2_to_imgmsg(image2, "bgr8"))

            i += 1
            rate.sleep()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", action="store", type=str, help="Dataset dir.", required=True
    )
    parser.add_argument(
        "--task",
        action="store",
        type=str,
        help="Task name.",
        default="",
        required=False,
    )
    parser.add_argument(
        "--episode",
        action="store",
        type=str,
        help="Episode name.",
        default=None,
        required=True,
    )

    parser.add_argument(
        "--img_left_topic",
        action="store",
        type=str,
        help="img_left_topic",
        default="/camera_l/color/image_raw",
        required=False,
    )
    parser.add_argument(
        "--img_right_topic",
        action="store",
        type=str,
        help="img_right_topic",
        default="/camera_r/color/image_raw",
        required=False,
    )

    parser.add_argument(
        "--master_arm_l_topic",
        action="store",
        type=str,
        help="master_arm_l_topic",
        default="/master/joint_left",
        required=False,
    )
    parser.add_argument(
        "--master_arm_r_topic",
        action="store",
        type=str,
        help="master_arm_r_topic",
        default="/master/joint_right",
        required=False,
    )
    parser.add_argument(
        "--master_eef_l_topic",
        action="store",
        type=str,
        help="master_eef_l_topic",
        default="/master/euler_left",
        required=False,
    )
    parser.add_argument(
        "--master_eef_r_topic",
        action="store",
        type=str,
        help="master_eef_r_topic",
        default="/master/euler_right",
        required=False,
    )

    parser.add_argument(
        "--frame_rate",
        action="store",
        type=int,
        help="frame_rate",
        default=30,
        required=False,
    )

    parser.add_argument(
        "--only_pub_master",
        action="store_true",
        help="slower motion w/ interpolation",
        required=False,
    )
    parser.add_argument(
        "--ee",
        action="store_true",
        help="control via end-effector",
        required=False,
    )

    args = parser.parse_args()
    if args.ee:
        euler_ctrl(args)
    else:
        joint_ctrl(args)
    # python -m teleop.ctrl.replay --root /mnt/som --task passover-test --episode align_v0_interp^C00000.h5 --only_pub_master --ee
