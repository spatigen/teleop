import time
import cv2
import h5py
import time
import threading
import numpy as np

from collections import deque
from cv_bridge import CvBridge

from teleop.util.function import *


class HDF5WriterSync:
    def __init__(
        self,
        path,
        w=640,
        h=480,
        dw=640,
        dh=480,
        chunk_size=128,
        compress=False,
        use_depth=False,
        camera_names={},
    ):
        self.chunk_size = chunk_size
        self.use_depth = use_depth
        self.compress = compress
        self.bridge = CvBridge()
        self.record = True

        self.init(path=path, w=w, h=h, dw=dw, dh=dh)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.listen, daemon=True)

    def init(self, path, w=640, h=480, dw=640, dh=480):
        self.image_l_deque = deque()
        self.image_r_deque = deque()
        self.depth_l_deque = deque()
        self.depth_r_deque = deque()
        self.arm_l_deque = deque()
        self.arm_r_deque = deque()
        self.eef_l_deque = deque()
        self.eef_r_deque = deque()

        chunk, k = self.chunk_size, 8  # 30hz vs. 200 hz
        self.queues = {
            ("image", "left", chunk): self.image_l_deque,
            ("image", "right", chunk): self.image_r_deque,
            ("qpos", "left", chunk * k): self.arm_l_deque,
            ("qpos", "right", chunk * k): self.arm_r_deque,
            ("epos", "left", chunk * k): self.eef_l_deque,
            ("epos", "right", chunk * k): self.eef_r_deque,
        }
        if self.use_depth:
            self.queues.update(
                {
                    ("depth", "left", chunk): self.depth_l_deque,
                    ("depth", "right", chunk): self.depth_r_deque,
                }
            )

        # create hdf5 writer and initialize necessary space
        self.raw = h5py.File(f"{path}.h5", "w", rdcc_nbytes=1024**2 * 2)
        self.raw.attrs["compress"] = self.compress > 0
        obs = self.raw.create_group("obs")
        image = obs.create_group("image")
        if self.use_depth:  # skip otherwise
            depth = obs.create_group("depth")
        act = self.raw.create_group("act")
        qpos = act.create_group("qpos")
        epos = act.create_group("epos")
        for key in ["left", "right"]:
            if not (self.compress > 0):
                _ = image.create_dataset(
                    f"{key}/raw",
                    (0, h, w, 3),
                    maxshape=(None, h, w, 3),
                    dtype="uint8",
                    chunks=(1, h, w, 3),
                    compression="gzip",
                    compression_opts=4,
                )
            else:
                _ = image.create_dataset(
                    f"{key}/raw", (0,), maxshape=(None,), dtype="uint8"
                )
                _ = image.create_dataset(
                    f"{key}/len", (0,), maxshape=(None,), dtype="int32"
                )
                _ = image.create_dataset(f"{key}/sum", (1,), dtype="int64")
            _ = image.create_dataset(
                f"{key}/ts", (0,), maxshape=(None,), dtype="int64", chunks=(1,)
            )
            cnt = image.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

            if self.use_depth:  # skip
                _ = depth.create_dataset(
                    f"{key}/raw",
                    (0, dh, dw),
                    maxshape=(None, dh, dw),
                    dtype="uint16",
                    chunks=(1, dh, dw),
                    compression="gzip",
                    compression_opts=4,
                )
                _ = depth.create_dataset(
                    f"{key}/ts", (0,), maxshape=(None,), dtype="int64", chunks=(1,)
                )
                cnt = depth.create_dataset(f"{key}/cnt", (1,), dtype="int64")
                cnt[0] = 0

            _ = qpos.create_dataset(
                f"{key}/raw", (0, 7), maxshape=(None, 7), dtype="float64", chunks=(1, 7)
            )
            _ = qpos.create_dataset(
                f"{key}/vel", (0, 7), maxshape=(None, 7), dtype="float64", chunks=(1, 7)
            )
            _ = qpos.create_dataset(
                f"{key}/eff", (0, 7), maxshape=(None, 7), dtype="float64", chunks=(1, 7)
            )
            _ = qpos.create_dataset(
                f"{key}/ts", (0,), maxshape=(None,), dtype="int64", chunks=(1,)
            )
            cnt = qpos.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

            _ = epos.create_dataset(
                f"{key}/raw", (0, 7), maxshape=(None, 7), dtype="float64", chunks=(1, 7)
            )
            _ = epos.create_dataset(
                f"{key}/ts", (0,), maxshape=(None,), dtype="int64", chunks=(1,)
            )
            cnt = epos.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

    def cache(self, msg, primary, secondary):
        if primary == "image":
            q = self.image_l_deque if secondary == "left" else self.image_r_deque
        elif primary == "depth":
            q = self.depth_l_deque if secondary == "left" else self.depth_r_deque
        elif primary == "qpos":
            q = self.arm_l_deque if secondary == "left" else self.arm_r_deque
        elif primary == "epos":
            q = self.eef_l_deque if secondary == "left" else self.eef_r_deque
        q.append(msg)

    def append(self, msgs, primary, secondary):
        if primary == "image" or primary == "depth":
            k, ts_list, len_list, raw_list = len(msgs), [], [], []
            for msg in msgs:
                ts = msg.header.stamp
                ts = int(ts.secs * 1e9 + ts.nsecs)
                ts_list.append(ts)
                raw = self.bridge.imgmsg_to_cv2(msg, "passthrough")
                if not (self.compress > 0) or primary == "depth":
                    raw_list.append(raw)
                else:
                    success, raw = cv2.imencode(
                        ".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), self.compress]
                    )
                    if success:
                        raw_list.extend(raw)
                        len_list.append(len(raw))
                    else:
                        len_list.append(0)
            ts = np.array(ts_list)
            raw = np.stack(raw_list)

            cnt = self.raw[f"/obs/{primary}/{secondary}/cnt"][0]

            self.raw[f"/obs/{primary}/{secondary}/ts"].resize(cnt + k, axis=0)
            self.raw[f"/obs/{primary}/{secondary}/ts"][cnt : cnt + k] = ts

            if not (self.compress > 0) or primary == "depth":
                self.raw[f"/obs/{primary}/{secondary}/raw"].resize(cnt + k, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/raw"][cnt : cnt + k] = raw
            else:
                len_list = np.array(len_list)
                l1, l2 = self.raw[f"/obs/{primary}/{secondary}/sum"][0], len_list.sum()

                self.raw[f"/obs/{primary}/{secondary}/len"].resize(cnt + k, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/len"][cnt : cnt + k] = len_list

                self.raw[f"/obs/{primary}/{secondary}/raw"].resize(l1 + l2, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/raw"][l1 : l1 + l2] = raw

                self.raw[f"/obs/{primary}/{secondary}/sum"][0] += l2

            self.raw[f"/obs/{primary}/{secondary}/cnt"][0] += k
        elif primary == "qpos":
            k, ts_list, vel_list, eff_list, raw_list = len(msgs), [], [], [], []
            for msg in msgs:
                ts = msg.header.stamp
                ts = int(ts.secs * 1e9 + ts.nsecs)
                ts_list.append(ts)
                raw_list.append(np.array(msg.position))
                vel_list.append(np.array(msg.velocity))
                eff_list.append(np.array(msg.effort))
            ts = np.array(ts_list)
            raw = np.stack(raw_list)
            vel = np.stack(vel_list)
            eff = np.stack(eff_list)

            cnt = self.raw[f"/act/qpos/{secondary}/cnt"][0]

            self.raw[f"/act/qpos/{secondary}/ts"].resize(cnt + k, axis=0)
            self.raw[f"/act/qpos/{secondary}/ts"][cnt : cnt + k] = ts

            self.raw[f"/act/qpos/{secondary}/raw"].resize(cnt + k, axis=0)
            self.raw[f"/act/qpos/{secondary}/raw"][cnt : cnt + k] = raw

            self.raw[f"/act/qpos/{secondary}/vel"].resize(cnt + k, axis=0)
            self.raw[f"/act/qpos/{secondary}/vel"][cnt : cnt + k] = vel

            self.raw[f"/act/qpos/{secondary}/eff"].resize(cnt + k, axis=0)
            self.raw[f"/act/qpos/{secondary}/eff"][cnt : cnt + k] = eff

            self.raw[f"/act/qpos/{secondary}/cnt"][0] += k
        elif primary == "epos":
            k, ts_list, raw_list = len(msgs), [], []
            for msg in msgs:
                ts = msg.header.stamp
                ts = int(ts.secs * 1e9 + ts.nsecs)
                ts_list.append(ts)
                raw_list.append(stamped_pose_to_array(msg))
            ts = np.array(ts_list)
            raw = np.stack(raw_list)

            cnt = self.raw[f"/act/epos/{secondary}/cnt"][0]

            self.raw[f"/act/epos/{secondary}/ts"].resize(cnt + k, axis=0)
            self.raw[f"/act/epos/{secondary}/ts"][cnt : cnt + k] = ts

            self.raw[f"/act/epos/{secondary}/raw"].resize(cnt + k, axis=0)
            self.raw[f"/act/epos/{secondary}/raw"][cnt : cnt + k] = raw

            self.raw[f"/act/epos/{secondary}/cnt"][0] += k

    def listen(self):
        while self.recording():
            write = False
            for (primary, secondary, chunk), q in self.queues.items():
                batch = []
                while len(batch) < chunk and q:
                    batch.append(q.popleft())
                if not batch:
                    continue

                self.append(batch, primary, secondary)

                write = True
            if not write:
                time.sleep(0.005)
        self.flush_remains()

    def flush_remains(self):
        while True:
            write = False
            for (primary, secondary, chunk), q in self.queues.items():
                batch = []
                while len(batch) < chunk and q:
                    batch.append(q.popleft())
                if not batch:
                    continue
                self.append(batch, primary, secondary)
                write = True
            if not write:
                break

    def stopevent(self):
        self.stop_event.set()

    def recording(self):
        return self.record

    def start(self):
        self.thread.start()

    def close(self, **kwargs):
        self.stopevent()
        self.thread.join()

        self.raw.flush()
        self.raw.close()
