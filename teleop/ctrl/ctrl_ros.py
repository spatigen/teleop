import rospy
import logging
import threading
import numpy as np
from collections import deque

from cv_bridge import CvBridge
from std_msgs.msg import Header
from sensor_msgs.msg import JointState, Image

logger = logging.getLogger(__name__)

try:
    from piper_msgs.msg import PosCmd
except Exception as e:
    logger.info(f"{e}")

from teleop.util import array_to_stamped_pose


class RosOperator:
    def __init__(self, args):
        self.args = args
        self.init()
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
        self.puppet_arm_l_deque = deque()
        self.puppet_arm_r_deque = deque()
        self.puppet_arm_publish_lock = threading.Lock()
        self.puppet_arm_publish_lock.acquire()
        self.puppet_eef_l_deque = deque()
        self.puppet_eef_r_deque = deque()
        self.puppet_eef_publish_lock = threading.Lock()
        self.puppet_eef_publish_lock.acquire()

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

    def puppet_arm_publish(self, state_l, state_r):
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = rospy.Time.now()
        joint_state_msg.name = [
            "joint0",
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ]
        joint_state_msg.position = state_l
        self.puppet_arm_l_publisher.publish(joint_state_msg)
        joint_state_msg.position = state_r
        self.puppet_arm_r_publisher.publish(joint_state_msg)

    def puppet_eef_publish(self, state_l, state_r):
        eef_state_msg = PosCmd()
        eef_state_msg.header = Header()
        eef_state_msg.header.stamp = rospy.Time.now()

        array_to_stamped_pose(eef_state_msg, state_l)
        self.puppet_arm_l_publisher.publish(eef_state_msg)
        array_to_stamped_pose(eef_state_msg, state_l)
        self.puppet_arm_r_publisher.publish(eef_state_msg)

    def puppet_arm_publish_continuous(self, state_l, state_r):
        arm_l = arm_r = None
        rate = rospy.Rate(self.args.publish_rate)
        while True and not rospy.is_shutdown():
            if len(self.puppet_arm_l_deque) != 0:
                arm_l = list(self.puppet_arm_l_deque[-1].position)
            if len(self.puppet_arm_r_deque) != 0:
                arm_r = list(self.puppet_arm_r_deque[-1].position)
            if arm_l is None or arm_r is None:
                rate.sleep()
                continue
            else:
                break
        step, flag = 0, True
        arm_step_sizes = self.args.arm_step_sizes
        flag_l = [1 if state_l[i] - arm_l[i] > 0 else -1 for i in range(len(state_l))]
        flag_r = [1 if state_r[i] - arm_r[i] > 0 else -1 for i in range(len(state_r))]
        while flag and not rospy.is_shutdown():
            if self.puppet_arm_publish_lock.acquire(False):
                return
            diff_l = [abs(state_l[i] - arm_l[i]) for i in range(len(state_l))]
            diff_r = [abs(state_r[i] - arm_r[i]) for i in range(len(state_r))]
            flag = False
            for i in range(len(state_l)):
                if diff_l[i] < arm_step_sizes[i]:
                    arm_l[i] = state_l[i]
                else:
                    arm_l[i] += flag_l[i] * arm_step_sizes[i]
                    flag = True
            for i in range(len(state_r)):
                if diff_r[i] < arm_step_sizes[i]:
                    arm_r[i] = state_r[i]
                else:
                    arm_r[i] += flag_r[i] * arm_step_sizes[i]
                    flag = True
            joint_state_msg = JointState()
            joint_state_msg.header = Header()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = [
                "joint0",
                "joint1",
                "joint2",
                "joint3",
                "joint4",
                "joint5",
                "joint6",
            ]
            joint_state_msg.position = arm_l
            self.puppet_arm_l_publisher.publish(joint_state_msg)
            joint_state_msg.position = arm_r
            self.puppet_arm_r_publisher.publish(joint_state_msg)
            logger.info(f"publish continuous {step}")
            step += 1
            rate.sleep()

    def puppet_arm_publish_linear(self, state_l, state_r):
        num_step = 100
        arm_l = arm_r = None
        rate = rospy.Rate(200)
        while True and not rospy.is_shutdown():
            if len(self.puppet_arm_l_deque) != 0:
                arm_l = list(self.puppet_arm_l_deque[-1].position)
            if len(self.puppet_arm_r_deque) != 0:
                arm_r = list(self.puppet_arm_r_deque[-1].position)
            if arm_l is None or arm_r is None:
                rate.sleep()
                continue
            else:
                break

        traj_l_list = np.linspace(arm_l, state_l, num_step)
        traj_r_list = np.linspace(arm_r, state_r, num_step)

        for i in range(len(traj_l_list)):
            traj_l = traj_l_list[i]
            traj_r = traj_r_list[i]
            traj_l[-1] = state_l[-1]
            traj_r[-1] = state_r[-1]
            joint_state_msg = JointState()
            joint_state_msg.header = Header()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = [
                "joint0",
                "joint1",
                "joint2",
                "joint3",
                "joint4",
                "joint5",
                "joint6",
            ]
            joint_state_msg.position = traj_l
            self.puppet_arm_l_publisher.publish(joint_state_msg)
            joint_state_msg.position = traj_r
            self.puppet_arm_r_publisher.publish(joint_state_msg)
            logger.info(f"publish linear {i}")
            rate.sleep()

    def puppet_eef_publish_linear(self, state_l, state_r):
        num_step = 100
        arm_l = arm_r = None
        rate = rospy.Rate(200)
        while True and not rospy.is_shutdown():
            if len(self.puppet_arm_l_deque) != 0:
                arm_l = list(self.puppet_arm_l_deque[-1].position)
            if len(self.puppet_arm_r_deque) != 0:
                arm_r = list(self.puppet_arm_r_deque[-1].position)
            if arm_l is None or arm_r is None:
                rate.sleep()
                continue
            else:
                break

        traj_l_list = np.linspace(arm_l, state_l, num_step)
        traj_r_list = np.linspace(arm_r, state_r, num_step)

        for i in range(len(traj_l_list)):
            traj_l = traj_l_list[i]
            traj_r = traj_r_list[i]
            traj_l[-1] = state_l[-1]
            traj_r[-1] = state_r[-1]
            eef_state_msg = PosCmd()
            eef_state_msg.header = Header()
            eef_state_msg.header.stamp = rospy.Time.now()
            array_to_stamped_pose(eef_state_msg, state_l)
            self.puppet_arm_l_publisher.publish(eef_state_msg)
            array_to_stamped_pose(eef_state_msg, state_l)
            self.puppet_arm_r_publisher.publish(eef_state_msg)
            logger.info(f"publish linear {i}")
            rate.sleep()

    def puppet_arm_publish_continuous_thread(self, state_l, state_r):
        if self.puppet_arm_publish_thread is not None:
            self.puppet_arm_publish_lock.release()
            self.puppet_arm_publish_thread.join()
            self.puppet_arm_publish_lock.acquire(False)
            self.puppet_arm_publish_thread = None
        self.puppet_arm_publish_thread = threading.Thread(
            target=self.puppet_arm_publish_continuous, args=(state_l, state_r)
        )
        self.puppet_arm_publish_thread.start()

    def get_frame(self):
        if any(len(self.image_deques[name]) == 0 for name in self.args.camera_names):
            return False
        if self.args.use_depth_image:
            if any(
                len(self.depth_deques[name]) == 0 for name in self.args.camera_names
            ):
                return False

        frametime = [
            self.image_deques[name][-1].header.stamp.to_sec()
            for name in self.args.camera_names
        ]
        if self.args.use_depth_image:
            frametime.extend(
                [
                    self.depth_deques[name][-1].header.stamp.to_sec()
                    for name in self.args.camera_names
                ]
            )
        frametime = min(frametime)

        if any(
            [
                self.image_deques[name][-1].header.stamp.to_sec() < frametime
                for name in self.args.camera_names
            ]
        ):
            return False
        if self.args.use_depth_image:
            if any(
                [
                    self.depth_deques[name][-1].header.stamp.to_sec() < frametime
                    for name in self.args.camera_names
                ]
            ):
                return False

        if self.args.use_eef_ctrl and (
            len(self.puppet_eef_l_deque) == 0
            or self.puppet_eef_l_deque[-1].header.stamp.to_sec() < frametime
            or len(self.puppet_eef_r_deque) == 0
            or self.puppet_eef_r_deque[-1].header.stamp.to_sec() < frametime,
        ):
            return False

        if not self.args.use_eef_ctrl and (
            len(self.puppet_arm_l_deque) == 0
            or self.puppet_arm_l_deque[-1].header.stamp.to_sec() < frametime
            or len(self.puppet_arm_r_deque) == 0
            or self.puppet_arm_r_deque[-1].header.stamp.to_sec() < frametime
        ):
            return False

        image_dict = {}
        for name in self.args.camera_names:
            while self.image_deques[name][0].header.stamp.to_sec() < frametime:
                self.image_deques[name].popleft()
            image_dict[name] = self.bridge.imgmsg_to_cv2(
                self.image_deques[name].popleft(), "passthrough"
            )

        depth_dict = {}
        if self.args.use_depth_image:
            for name in self.args.camera_names:
                while self.depth_deques[name][0].header.stamp.to_sec() < frametime:
                    self.depth_deques[name].popleft()
                depth_dict[name] = self.bridge.imgmsg_to_cv2(
                    self.depth_deques[name].popleft(), "passthrough"
                )
        if self.args.use_eef_ctrl:
            while self.puppet_eef_l_deque[0].header.stamp.to_sec() < frametime:
                self.puppet_eef_l_deque.popleft()
            puppet_arm_l = self.puppet_eef_l_deque.popleft()

            while self.puppet_eef_r_deque[0].header.stamp.to_sec() < frametime:
                self.puppet_eef_r_deque.popleft()
            puppet_arm_r = self.puppet_eef_r_deque.popleft()
        else:
            while self.puppet_arm_l_deque[0].header.stamp.to_sec() < frametime:
                self.puppet_arm_l_deque.popleft()
            puppet_arm_l = self.puppet_arm_l_deque.popleft()

            while self.puppet_arm_r_deque[0].header.stamp.to_sec() < frametime:
                self.puppet_arm_r_deque.popleft()
            puppet_arm_r = self.puppet_arm_r_deque.popleft()

        return (image_dict, depth_dict, puppet_arm_l, puppet_arm_r)

    def image_l_callback(self, msg):
        if len(self.image_l_deque) >= self.max_deque_size:
            self.image_l_deque.popleft()
        self.image_l_deque.append(msg)

    def image_r_callback(self, msg):
        if len(self.image_r_deque) >= self.max_deque_size:
            self.image_r_deque.popleft()
        self.image_r_deque.append(msg)

    def image_f_callback(self, msg):
        if len(self.image_f_deque) >= self.max_deque_size:
            self.image_f_deque.popleft()
        self.image_f_deque.append(msg)

    def image_b_callback(self, msg):
        if len(self.image_b_deque) >= self.max_deque_size:
            self.image_b_deque.popleft()
        self.image_b_deque.append(msg)

    def depth_l_callback(self, msg):
        if len(self.depth_l_deque) >= self.max_deque_size:
            self.depth_l_deque.popleft()
        self.depth_l_deque.append(msg)

    def depth_r_callback(self, msg):
        if len(self.depth_r_deque) >= self.max_deque_size:
            self.depth_r_deque.popleft()
        self.depth_r_deque.append(msg)

    def depth_f_callback(self, msg):
        if len(self.depth_f_deque) >= self.max_deque_size:
            self.depth_f_deque.popleft()
        self.depth_f_deque.append(msg)

    def depth_b_callback(self, msg):
        if len(self.depth_b_deque) >= self.max_deque_size:
            self.depth_b_deque.popleft()
        self.depth_b_deque.append(msg)

    def puppet_arm_l_callback(self, msg):
        if len(self.puppet_arm_l_deque) >= self.max_deque_size:
            self.puppet_arm_l_deque.popleft()
        self.puppet_arm_l_deque.append(msg)

    def puppet_arm_r_callback(self, msg):
        if len(self.puppet_arm_r_deque) >= self.max_deque_size:
            self.puppet_arm_r_deque.popleft()
        self.puppet_arm_r_deque.append(msg)

    def puppet_eef_l_callback(self, msg):
        if len(self.puppet_eef_l_deque) >= self.max_deque_size:
            self.puppet_eef_l_deque.popleft()
        self.puppet_eef_l_deque.append(msg)

    def puppet_eef_r_callback(self, msg):
        if len(self.puppet_eef_r_deque) >= self.max_deque_size:
            self.puppet_eef_r_deque.popleft()
        self.puppet_eef_r_deque.append(msg)

    def init_ros(self):
        rospy.init_node("robot_state_publisher", anonymous=True)
        for name in self.args.camera_names:
            topic, callback = self.image_topics[name]
            rospy.Subscriber(topic, Image, callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth_image:
            for name in self.args.camera_names:
                topic, callback = self.depth_topics[name]
                rospy.Subscriber(
                    topic, Image, callback, queue_size=1000, tcp_nodelay=True
                )

        if self.args.use_eef_ctrl:
            rospy.Subscriber(
                self.args.puppet_eef_l_topic,
                JointState,
                self.puppet_eef_l_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                self.args.puppet_eef_r_topic,
                JointState,
                self.puppet_eef_r_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            self.puppet_arm_l_publisher = rospy.Publisher(
                self.args.puppet_eef_l_cmd_topic, PosCmd, queue_size=10
            )
            self.puppet_arm_r_publisher = rospy.Publisher(
                self.args.puppet_eef_r_cmd_topic, PosCmd, queue_size=10
            )
        else:
            rospy.Subscriber(
                self.args.puppet_arm_l_topic,
                JointState,
                self.puppet_arm_l_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                self.args.puppet_arm_r_topic,
                JointState,
                self.puppet_arm_r_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            self.puppet_arm_l_publisher = rospy.Publisher(
                self.args.puppet_arm_l_cmd_topic, JointState, queue_size=10
            )
            self.puppet_arm_r_publisher = rospy.Publisher(
                self.args.puppet_arm_r_cmd_topic, JointState, queue_size=10
            )
