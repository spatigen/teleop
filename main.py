import os
import sys
import time
import h5py
import dm_env

import cv2
import rospy
import threading
import collections
import numpy as np

from collections import deque
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge

from teleop.util import *
from teleop.data import *

# adapted from *_endpose.py and save the raw data
#


class RosOperator:
    def __init__(self, args):
        self.args = args
        self.init()
        self.init_raw()
        self.init_ros()

    def init(self):
        self.bridge = CvBridge()
        self.image_l_deque = deque()
        self.image_r_deque = deque()
        self.image_f_deque = deque()
        self.depth_l_deque = deque()
        self.depth_r_deque = deque()
        self.depth_f_deque = deque()
        self.master_arm_l_deque = deque()
        self.master_arm_r_deque = deque()
        self.master_eef_l_deque = deque()
        self.master_eef_r_deque = deque()

    def init_raw(self):
        if not self.args.raw:
            return
        self.lock = threading.Lock()
        self.record = False

    def enable_raw(self, name):
        with self.lock:
            assert not self.record
            writer_cls = HDF5Writersync if self.args.sync else HDF5WriterAsync
            self.writer = writer_cls(
                f"{self.args.root}/{self.args.task}/{name}",
                w=self.args.width,
                h=self.args.height,
                dw=self.args.dwidth,
                dh=self.args.dheight,
                compress=self.args.compress,
                use_depth=self.args.use_depth,
            )
            self.record = self.writer.record = True
            self.writer.start()

    def disable_raw(self, save=True):
        with self.lock:
            if not self.record:
                return
            self.writer.stopevent()  # thread signals
            self.record = self.writer.record = False
            self.writer.close(save=save)
            self.writer = None

    def read_frame(self):
        if (
            len(self.image_l_deque) == 0
            or len(self.image_r_deque) == 0
            or len(self.image_f_deque) == 0
            or (
                self.args.use_depth
                and (
                    len(self.depth_l_deque) == 0
                    or len(self.depth_r_deque) == 0
                    or len(self.depth_f_deque) == 0
                )
            )
        ):
            return False
        if self.args.use_depth and self.args.depth_as_reference:
            frame_time = min(
                [
                    self.image_l_deque[-1].header.stamp.to_sec(),
                    self.image_r_deque[-1].header.stamp.to_sec(),
                    self.image_f_deque[-1].header.stamp.to_sec(),
                    self.depth_l_deque[-1].header.stamp.to_sec(),
                    self.depth_r_deque[-1].header.stamp.to_sec(),
                    self.depth_f_deque[-1].header.stamp.to_sec(),
                ]
            )
        else:
            frame_time = min(
                [
                    self.image_l_deque[-1].header.stamp.to_sec(),
                    self.image_r_deque[-1].header.stamp.to_sec(),
                    self.image_f_deque[-1].header.stamp.to_sec(),
                ]
            )

        if (
            len(self.image_l_deque) == 0
            or self.image_l_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.image_r_deque) == 0
            or self.image_r_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.image_f_deque) == 0
            or self.image_f_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.master_arm_l_deque) == 0
            or self.master_arm_l_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.master_arm_r_deque) == 0
            or self.master_arm_r_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.master_eef_l_deque) == 0
            or self.master_eef_l_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.master_eef_r_deque) == 0
            or self.master_eef_r_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth and (
            len(self.depth_l_deque) == 0
            or self.depth_l_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth and (
            len(self.depth_r_deque) == 0
            or self.depth_r_depth_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth and (
            len(self.depth_f_deque) == 0
            or self.depth_f_depth_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False

        ts = {}  # timestamps

        while self.image_l_deque[0].header.stamp.to_sec() < frame_time:
            self.image_l_deque.popleft()
        image_l = self.image_l_deque.popleft()
        stamp = image_l.header.stamp
        stamp_l = int(stamp.secs * 1e9 + stamp.nsecs)
        image_l = self.bridge.imgmsg_to_cv2(image_l, "passthrough")

        while self.image_r_deque[0].header.stamp.to_sec() < frame_time:
            self.image_r_deque.popleft()
        image_r = self.image_r_deque.popleft()
        stamp = image_r.header.stamp
        stamp_r = int(stamp.secs * 1e9 + stamp.nsecs)
        image_r = self.bridge.imgmsg_to_cv2(image_r, "passthrough")

        while self.image_f_deque[0].header.stamp.to_sec() < frame_time:
            self.image_f_deque.popleft()
        image_f = self.image_f_deque.popleft()
        stamp = image_f.header.stamp
        stamp_f = int(stamp.secs * 1e9 + stamp.nsecs)
        image_f = self.bridge.imgmsg_to_cv2(image_f, "passthrough")
        ts["image"] = np.array([stamp_l, stamp_r, stamp_f])

        while self.master_arm_l_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_l_deque.popleft()
        master_arm_l = self.master_arm_l_deque.popleft()
        stamp = master_arm_l.header.stamp
        stamp_l = int(stamp.secs * 1e9 + stamp.nsecs)

        while self.master_arm_r_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_r_deque.popleft()
        master_arm_r = self.master_arm_r_deque.popleft()
        stamp = master_arm_r.header.stamp
        stamp_r = int(stamp.secs * 1e9 + stamp.nsecs)
        ts["qpos"] = np.array([stamp_l, stamp_r])

        while self.master_eef_l_deque[0].header.stamp.to_sec() < frame_time:
            self.master_eef_l_deque.popleft()
        master_eef_l = self.master_eef_l_deque.popleft()
        stamp = master_eef_l.header.stamp
        stamp_l = int(stamp.secs * 1e9 + stamp.nsecs)

        while self.master_eef_r_deque[0].header.stamp.to_sec() < frame_time:
            self.master_eef_r_deque.popleft()
        master_eef_r = self.master_eef_r_deque.popleft()
        stamp = master_eef_r.header.stamp
        stamp_r = int(stamp.secs * 1e9 + stamp.nsecs)
        ts["epos"] = np.array([stamp_l, stamp_r])

        depth_l = depth_r = depth_f = None
        if self.args.use_depth:
            while self.depth_l_deque[0].header.stamp.to_sec() < frame_time:
                self.depth_l_deque.popleft()
            depth_l = self.depth_l_deque.popleft()
            stamp = depth_l.header.stamp
            stamp_l = int(stamp.secs * 1e9 + stamp.nsecs)
            depth_l = self.bridge.imgmsg_to_cv2(depth_l, "passthrough")

            while self.depth_r_deque[0].header.stamp.to_sec() < frame_time:
                self.depth_r_deque.popleft()
            depth_r = self.depth_r_deque.popleft()
            stamp = depth_r.header.stamp
            stamp_r = int(stamp.secs * 1e9 + stamp.nsecs)
            depth_r = self.bridge.imgmsg_to_cv2(depth_r, "passthrough")

            while self.depth_f_deque[0].header.stamp.to_sec() < frame_time:
                self.depth_f_deque.popleft()
            depth_f = self.depth_f_deque.popleft()
            stamp = depth_f.header.stamp
            stamp_f = int(stamp.secs * 1e9 + stamp.nsecs)
            depth_f = self.bridge.imgmsg_to_cv2(depth_f, "passthrough")
            ts["depth"] = np.array([stamp_l, stamp_r, stamp_f])

        return (
            image_l,
            image_r,
            image_f,
            depth_l,
            depth_r,
            depth_f,
            master_arm_l,
            master_arm_r,
            master_eef_l,
            master_eef_r,
            ts,
        )

    def image_l_callback(self, msg):
        if len(self.image_l_deque) >= 2000:
            self.image_l_deque.popleft()
        self.image_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "left")

    def image_r_callback(self, msg):
        if len(self.image_r_deque) >= 2000:
            self.image_r_deque.popleft()
        self.image_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "right")

    def image_f_callback(self, msg):
        if len(self.image_f_deque) >= 2000:
            self.image_f_deque.popleft()
        self.image_f_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "front")

    def depth_l_callback(self, msg):
        if len(self.depth_l_deque) >= 2000:
            self.depth_l_deque.popleft()
        self.depth_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "left")

    def depth_r_callback(self, msg):
        if len(self.depth_r_deque) >= 2000:
            self.depth_r_deque.popleft()
        self.depth_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "right")

    def depth_f_callback(self, msg):
        if len(self.depth_f_deque) >= 2000:
            self.depth_f_deque.popleft()
        self.depth_f_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "front")

    def master_arm_l_callback(self, msg):
        if len(self.master_arm_l_deque) >= 2000:
            self.master_arm_l_deque.popleft()
        self.master_arm_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "qpos", "left")

    def master_arm_r_callback(self, msg):
        if len(self.master_arm_r_deque) >= 2000:
            self.master_arm_r_deque.popleft()
        self.master_arm_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "qpos", "right")

    def master_eef_l_callback(self, msg):
        if len(self.master_eef_l_deque) >= 2000:
            self.master_eef_l_deque.popleft()
        self.master_eef_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "epos", "left")

    def master_eef_r_callback(self, msg):
        if len(self.master_eef_r_deque) >= 2000:
            self.master_eef_r_deque.popleft()
        self.master_eef_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "epos", "right")

    def init_ros(self):
        rospy.init_node("robot_state_recorder", anonymous=True)
        rospy.Subscriber(
            self.args.image_l_topic,
            Image,
            self.image_l_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.args.image_r_topic,
            Image,
            self.image_r_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.args.image_f_topic,
            Image,
            self.image_f_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        if self.args.use_depth:
            rospy.Subscriber(
                self.args.depth_l_topic,
                Image,
                self.depth_l_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                self.args.depth_r_topic,
                Image,
                self.depth_r_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                self.args.depth_f_topic,
                Image,
                self.depth_f_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )

        rospy.Subscriber(
            self.args.master_arm_l_topic,
            JointState,
            self.master_arm_l_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.args.master_arm_r_topic,
            JointState,
            self.master_arm_r_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )

        rospy.Subscriber(
            self.args.master_eef_l_topic,
            PoseStamped,
            self.master_eef_l_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.args.master_eef_r_topic,
            PoseStamped,
            self.master_eef_r_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )

    def process(self, events, root, idx, debug=True):
        # default
        image_dict = dict()
        for camera_name in self.args.camera_names:
            image_dict[camera_name] = np.random.randint(
                0, 255, size=(self.args.height, self.args.width, 3), dtype=np.uint8
            )
        count, steps, actions, eeposes = 0, [], [], []

        while (
            not events["start_recording"]
            and not events["stop_recording"]
            and not rospy.is_shutdown()
        ):
            print("hit the space key to start")
            time.sleep(1)
        events["in_recording"] = True
        events["start_recording"] = False

        if self.args.raw:  # save the raw data
            self.enable_raw(f"raw_{idx:06d}")

        # >>>>>>>>>>> BEGIN
        if not self.args.online:  # do not do online matching
            rate = rospy.Rate(self.args.fps)
            while (count < self.args.ts_max + 1) and not rospy.is_shutdown():
                if events["exit_early"] and count + 10 < self.args.ts_max:
                    events["exit_early"] = False
                    break
                time.sleep(1 - 1 / self.args.fps - 0.05)
                if rospy.is_shutdown():
                    sys.exit(-1)
                rate.sleep()
                count += 1
                print(f"elapsed {count}")
            return [], [], []
        # <<<<<<<<<<< END

        rate = rospy.Rate(self.args.fps)
        while (count < self.args.ts_max + 1) and not rospy.is_shutdown():
            if events["exit_early"] and count + 10 < self.args.ts_max:
                events["exit_early"] = False
                break

            # collect frame
            result = self.read_frame()
            if not result:
                if debug:
                    print("sync failed")
                    debug = False
                rate.sleep()
                continue
            debug = True

            count += 1
            (
                image_l,
                image_r,
                image_f,
                depth_l,
                depth_r,
                depth_f,
                master_arm_l,
                master_arm_r,
                master_eef_l,
                master_eef_r,
                ts,
            ) = result

            # image & depth
            image_dict = dict()
            image_dict[self.args.camera_names[0]] = image_l
            image_dict[self.args.camera_names[1]] = image_r
            image_dict[self.args.camera_names[2]] = image_f

            obs = collections.OrderedDict()
            obs["image"] = image_dict
            if self.args.use_depth:
                depth_dict = dict()
                depth_dict[self.args.camera_names[0]] = depth_l
                depth_dict[self.args.camera_names[1]] = depth_r
                depth_dict[self.args.camera_names[2]] = depth_f
                obs["depth"] = depth_dict

            # joint position & end pose
            obs["qpos"] = np.concatenate(
                (
                    np.array(master_arm_l.position),
                    np.array(master_arm_r.position),
                ),
                axis=0,
            )
            obs["qvel"] = np.concatenate(
                (
                    np.array(master_arm_l.velocity),
                    np.array(master_arm_r.velocity),
                ),
                axis=0,
            )
            obs["qeff"] = np.concatenate(
                (np.array(master_arm_l.effort), np.array(master_arm_r.effort)),
                axis=0,
            )
            obs["epos"] = np.concatenate(
                (
                    stamped_pose_to_array(master_eef_l),
                    stamped_pose_to_array(master_eef_r),
                ),
                axis=0,
            )
            obs["ts"] = ts

            # frame 0
            if count == 1:
                ts = dm_env.TimeStep(
                    step_type=dm_env.StepType.FIRST,
                    reward=None,
                    discount=None,
                    observation=obs,
                )
                steps.append(ts)
                continue

            # intermediate frames
            ts = dm_env.TimeStep(
                step_type=dm_env.StepType.MID,
                reward=None,
                discount=None,
                observation=obs,
            )

            qpos = obs["qpos"]
            epos = obs["epos"]
            actions.append(qpos)
            eeposes.append(epos)
            steps.append(ts)
            print(f"frame data {count}")
            if rospy.is_shutdown():
                sys.exit(-1)
            rate.sleep()

        print(f"|steps| {len(steps)} |actions| {len(actions)}")
        return steps, actions, eeposes


def close_operator(operator):
    print("try closing all file handlers")
    if hasattr(operator, "writer") and operator.writer is not None:
        operator.writer.close(save=False)


def main():
    args = parse_arguments()
    episode_idx = args.episode_idx

    root = os.path.join(args.root, args.task)
    os.makedirs(root, exist_ok=True)

    try:
        operator = RosOperator(args)

        listener, events = init_keyboard_listener()

        while episode_idx < args.episode_max:
            events["start_recording"] = False
            if events["stop_recording"]:
                break

            steps, actions, eeposes = operator.process(events, root, episode_idx)

            if args.raw:  # ensure this will always be executed to safely close files
                events["in_saving"] = True
                operator.disable_raw(save=not events["stop_recording"])
                events["in_saving"] = False
            if len(actions) < 1 and args.online:
                continue
            if args.online:
                path = os.path.join(root, f"align_{episode_idx:06d}")
                save_data(args, steps, actions, eeposes, path)
            episode_idx += 1

        if not is_headless() and listener is not None:
            listener.stop()
        close_operator(operator)
    except Exception:
        close_operator(operator)


if __name__ == "__main__":
    main()

# python teleop.py --root ~/data --ts_max 500 --episode_idx 0
