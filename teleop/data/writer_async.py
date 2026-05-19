import os
import time
import cv2
import h5py
import time
import traceback
import threading
import numpy as np

from collections import deque
from cv_bridge import CvBridge

from teleop.util.function import *


class HDF5WriterAsync:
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
        self.camera_names = camera_names
        self.chunk_size = chunk_size
        self.use_depth = use_depth
        self.compress = compress
        self.bridge = CvBridge()
        self.record = True
        self.factor = 8
        self.path = path

        # chunk, k = self.chunk_size, self.factor  # 30hz vs. 200 hz

        try:
            self.init(path=path, w=w, h=h, dw=dw, dh=dh)
        except Exception:
            traceback.print_exc()
            self.close()

    def init(self, path, w=640, h=480, dw=640, dh=480):
        self.image_l_deque = deque()
        self.image_r_deque = deque()
        self.image_f_deque = deque()
        self.image_b_deque = deque()
        self.depth_l_deque = deque()
        self.depth_r_deque = deque()
        self.depth_f_deque = deque()
        self.depth_b_deque = deque()
        self.arm_l_deque = deque()
        self.arm_r_deque = deque()
        self.eef_l_deque = deque()
        self.eef_r_deque = deque()

        self.deques = {
            "image": {
                "left": self.image_l_deque,
                "right": self.image_r_deque,
                "front": self.image_f_deque,
                "back": self.image_b_deque,
            },
            "depth": {
                "left": self.depth_l_deque,
                "right": self.depth_r_deque,
                "front": self.depth_f_deque,
                "back": self.depth_b_deque,
            },
        }

        self.queues = {
            "image": {
                ("image", "left", self.chunk_size): self.image_l_deque,
                ("image", "right", self.chunk_size): self.image_r_deque,
                ("image", "front", self.chunk_size): self.image_f_deque,
                ("image", "back", self.chunk_size): self.image_b_deque,
            },
            "robot": {
                ("qpos", "left", self.chunk_size * self.factor): self.arm_l_deque,
                ("qpos", "right", self.chunk_size * self.factor): self.arm_r_deque,
                ("epos", "left", self.chunk_size * self.factor): self.eef_l_deque,
                ("epos", "right", self.chunk_size * self.factor): self.eef_r_deque,
            },
        }
        # isolated read & write
        self.stop_event = threading.Event()
        self._threads = [
            threading.Thread(
                target=self.listen, args=(self.queues["image"],), daemon=True
            ),
            threading.Thread(
                target=self.listen, args=(self.queues["robot"],), daemon=True
            ),
        ]
        if self.use_depth:
            self.queues.update(
                {
                    "depth": {
                        ("depth", "left", self.chunk_size): self.depth_l_deque,
                        ("depth", "right", self.chunk_size): self.depth_r_deque,
                        ("depth", "front", self.chunk_size): self.depth_f_deque,
                        ("depth", "back", self.chunk_size): self.depth_b_deque,
                    }
                }
            )
            self._threads.append(
                threading.Thread(
                    target=self.listen, args=(self.queues["depth"],), daemon=True
                )
            )

        # let's split joints / images / depths hdf5
        self._handlers = []
        self._init_raw(path=path, w=w, h=h, dw=dw, dh=dh)
        self._init_raw_image(path=path, w=w, h=h, dw=dw, dh=dh)
        self._init_raw_depth(path=path, w=w, h=h, dw=dw, dh=dh)

    def _init_raw(self, path, w=640, h=480, dw=640, dh=480):
        # create hdf5 writer and initialize necessary space
        self.raw = h5py.File(f"{path}.h5", "w", rdcc_nbytes=1024**2 * 4)
        self.raw.attrs["compress"] = self.compress > 0
        obs = self.raw.create_group("obs")
        image = obs.create_group("image")
        if self.use_depth:  # skip otherwise
            depth = obs.create_group("depth")
        act = self.raw.create_group("act")
        qpos = act.create_group("qpos")
        epos = act.create_group("epos")
        self._handlers.append(self.raw)
        for key in self.camera_names:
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
                    f"{key}/raw",
                    (0,),
                    maxshape=(None,),
                    dtype="uint8",
                    chunks=(1024**2 * 2,),
                )
                _ = image.create_dataset(
                    f"{key}/len",
                    (0,),
                    maxshape=(None,),
                    dtype="int32",
                    chunks=(self.chunk_size,),
                )
                _ = image.create_dataset(f"{key}/sum", (1,), dtype="int64")
            _ = image.create_dataset(
                f"{key}/ts",
                (0,),
                maxshape=(None,),
                dtype="int64",
                chunks=(self.chunk_size,),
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
                    f"{key}/ts",
                    (0,),
                    maxshape=(None,),
                    dtype="int64",
                    chunks=(self.chunk_size,),
                )
                cnt = depth.create_dataset(f"{key}/cnt", (1,), dtype="int64")
                cnt[0] = 0

            if key not in {"left", "right"}:  # does not apply to arms
                continue

            _ = qpos.create_dataset(
                f"{key}/raw",
                (0, 7),
                maxshape=(None, 7),
                dtype="float64",
                chunks=(self.chunk_size * self.factor, 7),
            )
            _ = qpos.create_dataset(
                f"{key}/vel",
                (0, 7),
                maxshape=(None, 7),
                dtype="float64",
                chunks=(self.chunk_size * self.factor, 7),
            )
            _ = qpos.create_dataset(
                f"{key}/eff",
                (0, 7),
                maxshape=(None, 7),
                dtype="float64",
                chunks=(self.chunk_size * self.factor, 7),
            )
            _ = qpos.create_dataset(
                f"{key}/ts",
                (0,),
                maxshape=(None,),
                dtype="int64",
                chunks=(self.chunk_size * self.factor,),
            )
            cnt = qpos.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

            _ = epos.create_dataset(
                f"{key}/raw",
                (0, 7),
                maxshape=(None, 7),
                dtype="float64",
                chunks=(self.chunk_size * self.factor, 7),
            )
            _ = epos.create_dataset(
                f"{key}/ts",
                (0,),
                maxshape=(None,),
                dtype="int64",
                chunks=(self.chunk_size * self.factor,),
            )
            cnt = epos.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

    def _init_raw_image(self, path, w=640, h=480, dw=640, dh=480):
        # create hdf5 writer and initialize necessary space
        self.raw_v = h5py.File(f"{path}_v.h5", "w", rdcc_nbytes=1024**2 * 2)
        obs = self.raw_v.create_group("obs")
        image = obs.create_group("image")
        self._handlers.append(self.raw_v)
        for key in self.camera_names:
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
                    f"{key}/raw",
                    (0,),
                    maxshape=(None,),
                    dtype="uint8",
                    chunks=(1024**2 * 2,),
                )
                _ = image.create_dataset(
                    f"{key}/len",
                    (0,),
                    maxshape=(None,),
                    dtype="int32",
                    chunks=(self.chunk_size,),
                )
                _ = image.create_dataset(f"{key}/sum", (1,), dtype="int64")
            _ = image.create_dataset(
                f"{key}/ts",
                (0,),
                maxshape=(None,),
                dtype="int64",
                chunks=(self.chunk_size,),
            )
            cnt = image.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

    def _init_raw_depth(self, path, w=640, h=480, dw=640, dh=480):
        # create hdf5 writer and initialize necessary space
        if not self.use_depth:
            return  # skip
        self.raw_d = h5py.File(f"{path}_d.h5", "w", rdcc_nbytes=1024**2 * 4)
        obs = self.raw_d.create_group("obs")
        depth = obs.create_group("depth")
        self._handlers.append(self.raw_d)
        for key in self.camera_names:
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
                f"{key}/ts",
                (0,),
                maxshape=(None,),
                dtype="int64",
                chunks=(self.chunk_size,),
            )
            cnt = depth.create_dataset(f"{key}/cnt", (1,), dtype="int64")
            cnt[0] = 0

    def merge_h5(self, f_base, f_fill, max_bytes=64 * 1024 * 1024):

        def visit(name, d_fill):
            if not isinstance(d_fill, h5py.Dataset):
                return

            if name not in f_base:
                raise KeyError(f"Dataset {name} missing in base file")

            d_base = f_base[name]

            # ---- sanity checks ----
            if d_base.dtype != d_fill.dtype:
                raise TypeError(f"Dtype mismatch for {name}")

            if d_base.ndim != d_fill.ndim:
                raise ValueError(f"Rank mismatch for {name}")

            # ---------- CASE 1: scalar-like stored as (1,) ----------
            if d_fill.shape == (1,) and (
                d_base.maxshape is None or d_base.maxshape == (1,)
            ):
                d_base[...] = d_fill[...]
                return

            # ---------- CASE 2: extendable dataset ----------
            if d_base.maxshape is not None and d_base.maxshape[0] is None:
                total = d_fill.shape[0]

                # resize destination once
                d_base.resize(d_fill.shape)

                # bytes per element along axis 0
                if d_fill.ndim == 1:
                    elem_bytes = d_fill.dtype.itemsize
                else:
                    elem_bytes = np.prod(d_fill.shape[1:]) * d_fill.dtype.itemsize

                step = max(1, max_bytes // elem_bytes)

                for start in range(0, total, step):
                    end = min(start + step, total)
                    d_base[start:end] = d_fill[start:end]
                return

            # ---------- CASE 3: fixed-size non-scalar ----------
            d_base[...] = d_fill[...]

        f_fill.visititems(visit)

    def cache(self, msg, primary, secondary):
        if self.stop_event.is_set():
            return  # accept no more
        if primary in {"image", "depth"}:
            q = self.deques[primary][secondary]
        elif primary == "qpos":
            q = self.arm_l_deque if secondary == "left" else self.arm_r_deque
        elif primary == "epos":
            q = self.eef_l_deque if secondary == "left" else self.eef_r_deque
        q.append(msg)

    def append(self, msgs, primary, secondary):
        if primary == "image" or primary == "depth":
            k, ts_list, len_list, raw_list = len(msgs), [], [], []
            raw_buffer = bytearray() if (self.compress > 0) else None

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
                        # raw_list.extend(raw)
                        raw_buffer.extend(raw.tobytes())
                        len_list.append(len(raw))
                    else:
                        len_list.append(0)
            ts = np.array(ts_list)
            # data = np.stack(raw_list)
            if not (self.compress > 0) or primary == "depth":
                data = np.stack(raw_list)
            else:
                data = np.frombuffer(raw_buffer, dtype=np.uint8)  # .copy() # shared mem

            raw = self.raw_v if primary == "image" else self.raw_d
            cnt = raw[f"/obs/{primary}/{secondary}/cnt"][0]

            raw[f"/obs/{primary}/{secondary}/ts"].resize(cnt + k, axis=0)
            raw[f"/obs/{primary}/{secondary}/ts"][cnt : cnt + k] = ts

            if not (self.compress > 0) or primary == "depth":
                raw[f"/obs/{primary}/{secondary}/raw"].resize(cnt + k, axis=0)
                raw[f"/obs/{primary}/{secondary}/raw"][cnt : cnt + k] = data
            else:
                len_list = np.array(len_list)
                l1, l2 = raw[f"/obs/{primary}/{secondary}/sum"][0], len_list.sum()

                raw[f"/obs/{primary}/{secondary}/len"].resize(cnt + k, axis=0)
                raw[f"/obs/{primary}/{secondary}/len"][cnt : cnt + k] = len_list

                raw[f"/obs/{primary}/{secondary}/raw"].resize(l1 + l2, axis=0)
                raw[f"/obs/{primary}/{secondary}/raw"][l1 : l1 + l2] = data

                raw[f"/obs/{primary}/{secondary}/sum"][0] += l2

            raw[f"/obs/{primary}/{secondary}/cnt"][0] += k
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

    def listen(self, queues):
        while self.recording():
            write = False
            for (primary, secondary, chunk), q in queues.items():
                batch = []
                while len(batch) < chunk and q:
                    batch.append(q.popleft())
                if not batch:
                    continue

                self.append(batch, primary, secondary)

                write = True
            if not write:
                time.sleep(0.005)
        self.flush_remains(queues)

    def flush_remains(self, queues):
        while True:
            write = False
            for (primary, secondary, chunk), q in queues.items():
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
        return not self.stop_event.is_set()

    def start(self):
        for thread in self._threads:
            thread.start()

    def print_dshape(self, raw, primary="image", secondary="left", info=""):
        info = (
            f"{info} @ {primary}/{secondary}\n"
            + f' ts {raw[f"/obs/{primary}/{secondary}/ts"].shape} '
            + f'raw {raw[f"/obs/{primary}/{secondary}/raw"].shape} '
        )
        if primary == "image" and self.compress > 0:
            info += (
                f'cnt {raw[f"/obs/{primary}/{secondary}/cnt"].shape} '
                + f'len {raw[f"/obs/{primary}/{secondary}/len"].shape} '
                + f'sum {raw[f"/obs/{primary}/{secondary}/sum"].shape} '
            )
        print(info)

    def close(self, save=True):
        self.stopevent()
        t0 = time.time()
        for thread in self._threads:
            thread.join()
        print(f"\033[32m\nSync'ing threads: {time.time() - t0:.1f}s.\033[0m")

        self.print_dshape(self.raw, primary="image", secondary="left", info="base")
        self.print_dshape(self.raw_v, primary="image", secondary="left", info="image")

        t0 = time.time()
        self.merge_h5(self.raw, self.raw_v)
        if self.use_depth:
            self.print_dshape(
                self.raw_d, primary="depth", secondary="left", info="depth"
            )
            self.merge_h5(self.raw, self.raw_d)
        print(f"\033[32m\nMerging h5 files: {time.time() - t0:.1f}s.\033[0m")

        self.print_dshape(self.raw, primary="image", secondary="left", info="base")
        if self.use_depth:
            self.print_dshape(self.raw, primary="depth", secondary="left", info="base")

        t0 = time.time()
        for handler in self._handlers:
            handler.flush()
            handler.close()
        print(f"\033[32m\nClosing h5 files: {time.time() - t0:.1f}s.\033[0m")

        t0 = time.time()
        os.remove(f"{self.path}_v.h5")
        if self.use_depth:
            os.remove(f"{self.path}_d.h5")
        if not save:  # remove empty file
            os.remove(f"{self.path}.h5")
        print(f"\033[32m\nPurging h5 files: {time.time() - t0:.1f}s.\033[0m")
