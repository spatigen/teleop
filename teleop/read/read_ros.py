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
        self.max_deque_size = 2000

    def init(self):
        self.bridge = CvBridge()
        self.image_l_deque = deque()
        self.image_r_deque = deque()
        self.image_f_deque = deque()
        self.image_b_deque = deque()
        self.depth_l_deque = deque()
        self.depth_r_deque = deque()
        self.depth_f_deque = deque()
        self.depth_b_deque = deque()
        self.master_arm_l_deque = deque()
        self.master_arm_r_deque = deque()
        self.master_eef_l_deque = deque()
        self.master_eef_r_deque = deque()

        self.image_deques = {
            "left": self.image_l_deque,
            "right": self.image_r_deque,
            "front": self.image_f_deque,
            "back": self.image_b_deque,
        }
        self.depth_deques = {
            "left": self.depth_l_deque,
            "right": self.depth_r_deque,
            "front": self.depth_f_deque,
            "back": self.depth_b_deque,
        }
        self.image_topics = {
            "left": (self.args.image_l_topic, self.image_l_callback),
            "right": (self.args.image_r_topic, self.image_r_callback),
            "front": (self.args.image_f_topic, self.image_f_callback),
            "back": (self.args.image_b_topic, self.image_b_callback),
        }
        self.depth_topics = {
            "left": (self.args.depth_l_topic, self.depth_l_callback),
            "right": (self.args.depth_r_topic, self.depth_r_callback),
            "front": (self.args.depth_f_topic, self.depth_f_callback),
            "back": (self.args.depth_b_topic, self.depth_b_callback),
        }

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
                camera_names=self.args.camera_names,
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
        if any(len(self.image_deques[name]) == 0 for name in self.args.camera_names):
            return False
        if self.args.use_depth:
            if any(
                len(self.depth_deques[name]) == 0 for name in self.args.camera_names
            ):
                return False

        frametime = [
            self.image_deques[name][-1].header.stamp.to_sec()
            for name in self.args.camera_names
        ]
        if self.args.use_depth and self.args.depth_as_reference:
            frametime.extend(
                [
                    self.depth_deques[name][-1].header.stamp.to_sec()
                    for name in self.args.camera_names
                ]
            )
        frametime = min(frametime)

        if any(
            self.image_deques[name][-1].header.stamp.to_sec() < frametime
            for name in self.args.camera_names
        ):
            return False
        if self.args.use_depth:
            if any(
                self.depth_deques[name][-1].header.stamp.to_sec() < frametime
                for name in self.args.camera_names
            ):
                return False

        if (
            len(self.master_arm_l_deque) == 0
            or self.master_arm_l_deque[-1].header.stamp.to_sec() < frame_time
            or len(self.master_arm_r_deque) == 0
            or self.master_arm_r_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.master_eef_l_deque) == 0
            or self.master_eef_l_deque[-1].header.stamp.to_sec() < frame_time
            or len(self.master_eef_r_deque) == 0
            or self.master_eef_r_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False

        ts = {}  # timestamps

        image_dict, ts_dict = {}, defaultdict(dict)
        for name in self.args.camera_names:
            while self.image_deques[name][0].header.stamp.to_sec() < frametime:
                self.image_deques[name].popleft()
            image = self.image_deques[name].popleft()
            stamp = image.header.stamp
            ts_dict["image"][name] = int(stamp.secs * 1e9 + stamp.nsecs)
            image_dict[name] = self.bridge.imgmsg_to_cv2(image, "passthrough")

        depth_dict = {}
        if self.args.use_depth:
            for name in self.args.camera_names:
                while self.depth_deques[name][0].header.stamp.to_sec() < frametime:
                    self.depth_deques[name].popleft()
                depth = self.depth_deques[name].popleft()
                stamp = depth.header.stamp
                ts_dict["depth"][name] = int(stamp.secs * 1e9 + stamp.nsecs)
                depth_dict[name] = self.bridge.imgmsg_to_cv2(depth, "passthrough")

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
        ts_dict["qpos"]["raw"] = np.array([stamp_l, stamp_r])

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
        ts_dict["epos"]["raw"] = np.array([stamp_l, stamp_r])

        return (
            image_dict,
            depth_dict,
            master_arm_l,
            master_arm_r,
            master_eef_l,
            master_eef_r,
            ts_dict,
        )

    def image_l_callback(self, msg):
        if len(self.image_l_deque) >= self.max_deque_size:
            self.image_l_deque.popleft()
        self.image_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "left")

    def image_r_callback(self, msg):
        if len(self.image_r_deque) >= self.max_deque_size:
            self.image_r_deque.popleft()
        self.image_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "right")

    def image_f_callback(self, msg):
        if len(self.image_f_deque) >= self.max_deque_size:
            self.image_f_deque.popleft()
        self.image_f_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "front")

    def image_b_callback(self, msg):
        if len(self.image_b_deque) >= self.max_deque_size:
            self.image_b_deque.popleft()
        self.image_b_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "image", "back")

    def depth_l_callback(self, msg):
        if len(self.depth_l_deque) >= self.max_deque_size:
            self.depth_l_deque.popleft()
        self.depth_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "left")

    def depth_r_callback(self, msg):
        if len(self.depth_r_deque) >= self.max_deque_size:
            self.depth_r_deque.popleft()
        self.depth_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "right")

    def depth_f_callback(self, msg):
        if len(self.depth_f_deque) >= self.max_deque_size:
            self.depth_f_deque.popleft()
        self.depth_f_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "front")

    def depth_b_callback(self, msg):
        if len(self.depth_b_deque) >= self.max_deque_size:
            self.depth_b_deque.popleft()
        self.depth_b_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "depth", "back")

    def master_arm_l_callback(self, msg):
        if len(self.master_arm_l_deque) >= self.max_deque_size:
            self.master_arm_l_deque.popleft()
        self.master_arm_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "qpos", "left")

    def master_arm_r_callback(self, msg):
        if len(self.master_arm_r_deque) >= self.max_deque_size:
            self.master_arm_r_deque.popleft()
        self.master_arm_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "qpos", "right")

    def master_eef_l_callback(self, msg):
        if len(self.master_eef_l_deque) >= self.max_deque_size:
            self.master_eef_l_deque.popleft()
        self.master_eef_l_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "epos", "left")

    def master_eef_r_callback(self, msg):
        if len(self.master_eef_r_deque) >= self.max_deque_size:
            self.master_eef_r_deque.popleft()
        self.master_eef_r_deque.append(msg)

        if self.args.raw:
            if not self.record:
                return
            self.writer.cache(msg, "epos", "right")

    def init_ros(self):
        rospy.init_node("robot_state_recorder", anonymous=True)
        for name in self.args.camera_names:
            topic, callback = self.image_topics[name]
            rospy.Subscriber(topic, Image, callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth:
            for name in self.args.camera_names:
                topic, callback = self.depth_topics[name]
                rospy.Subscriber(
                    topic, Image, callback, queue_size=1000, tcp_nodelay=True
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
                image_dict,
                depth_dict,
                master_arm_l,
                master_arm_r,
                master_eef_l,
                master_eef_r,
                ts,
            ) = result

            # image & depth
            obs = collections.OrderedDict()
            obs["image"] = image_dict
            if self.args.use_depth:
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
