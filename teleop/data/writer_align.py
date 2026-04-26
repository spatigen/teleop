import os, sys, time
import traceback
import argparse
import bisect
import h5py

import numpy as np
from typing import Dict

from scipy.interpolate import interp1d
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


@dataclass
class Message:
    data: np.array = None
    qpos: np.array = None
    qvel: np.array = None
    qeff: np.array = None
    epos: np.array = None
    lens: np.array = None
    ts: np.array = None


class H5Writer:
    def __init__(
        self,
        path,
        w=640,
        h=480,
        dw=640,
        dh=480,
        compress=False,
        use_depth=False,
        chunk_size=128,
    ):
        self.chunk_size = chunk_size
        self.use_depth = use_depth
        self.compress = compress
        self.init(path=path, w=w, h=h, dw=dw, dh=dh)

    def init(self, path, w=640, h=480, dw=640, dh=480):
        # create hdf5 writer and initialize necessary space
        self.raw = h5py.File(f"{path}", "w", rdcc_nbytes=1024**2 * 2)
        self.raw.attrs["compress"] = self.compress > 0
        obs = self.raw.create_group("obs")
        image = obs.create_group("image")
        if self.use_depth:  # skip otherwise
            depth = obs.create_group("depth")
        act = self.raw.create_group("act")
        qpos = act.create_group("qpos")
        epos = act.create_group("epos")
        for key in ["left", "right", "front"]:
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

            if key == "front":
                continue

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

    def append(self, msgs, primary, secondary, ichunk=None):
        if primary == "image" or primary == "depth":
            ts = msgs.ts if ichunk is None else msgs.ts[ichunk]
            raw = msgs.data if ichunk is None else msgs.data[ichunk]

            ts = ts.squeeze(-1)
            k = ts.shape[0]

            cnt = self.raw[f"/obs/{primary}/{secondary}/cnt"][0]

            self.raw[f"/obs/{primary}/{secondary}/ts"].resize(cnt + k, axis=0)
            self.raw[f"/obs/{primary}/{secondary}/ts"][cnt : cnt + k] = ts

            if not (self.compress > 0) or primary == "depth":
                self.raw[f"/obs/{primary}/{secondary}/raw"].resize(cnt + k, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/raw"][cnt : cnt + k] = raw
            else:
                len_list = msgs.lens if ichunk is None else msgs.lens[ichunk]
                len_list = len_list.squeeze(-1)
                l1, l2 = self.raw[f"/obs/{primary}/{secondary}/sum"][0], len_list.sum()

                self.raw[f"/obs/{primary}/{secondary}/len"].resize(cnt + k, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/len"][cnt : cnt + k] = len_list

                self.raw[f"/obs/{primary}/{secondary}/raw"].resize(l1 + l2, axis=0)
                self.raw[f"/obs/{primary}/{secondary}/raw"][l1 : l1 + l2] = raw

                self.raw[f"/obs/{primary}/{secondary}/sum"][0] += l2

            self.raw[f"/obs/{primary}/{secondary}/cnt"][0] += k
        elif primary == "qpos":
            ts = msgs.ts if ichunk is None else msgs.ts[ichunk]
            raw = msgs.qpos if ichunk is None else msgs.qpos[ichunk]
            vel = msgs.qvel if ichunk is None else msgs.qvel[ichunk]
            eff = msgs.qeff if ichunk is None else msgs.qeff[ichunk]

            ts = ts.squeeze(-1)
            k = ts.shape[0]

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
            ts = msgs.ts if ichunk is None else msgs.ts[ichunk]
            raw = msgs.epos if ichunk is None else msgs.epos[ichunk]

            ts = ts.squeeze(-1)
            k = ts.shape[0]

            cnt = self.raw[f"/act/epos/{secondary}/cnt"][0]

            self.raw[f"/act/epos/{secondary}/ts"].resize(cnt + k, axis=0)
            self.raw[f"/act/epos/{secondary}/ts"][cnt : cnt + k] = ts

            self.raw[f"/act/epos/{secondary}/raw"].resize(cnt + k, axis=0)
            self.raw[f"/act/epos/{secondary}/raw"][cnt : cnt + k] = raw

            self.raw[f"/act/epos/{secondary}/cnt"][0] += k

    def close(self):
        self.raw.flush()
        self.raw.close()


def align_sensor_data_with_nearest(
    image_left_ts: np.ndarray,
    image_right_ts: np.ndarray,
    image_front_ts: np.ndarray,
    qpos_left_ts: np.ndarray,
    qpos_right_ts: np.ndarray,
    epos_left_ts: np.ndarray,
    epos_right_ts: np.ndarray,
    max_time_diff_ms: float = 16.0,
    **kargs,
) -> Dict:
    """
    Align timestamps from sensor streams to image stream.
    Returns indices of nearest robot data for each image timestamp.

    Args:
        image_left_ts: timestamps for left camera (baseline, ~30Hz)
        image_right_ts: timestamps for right camera
        image_front_ts: timestamps for front camera
        qpos_left_ts: timestamps for left arm joints (200Hz)
        qpos_right_ts: timestamps for right arm joints (200Hz)
        epos_left_ts: timestamps for left arm end-effector (200Hz)
        epos_right_ts: timestamps for right arm end-effector (200Hz)
        max_time_diff_ms: maximum allowed time difference for alignment (milliseconds)

    Returns:
        Dictionary with aligned indices for all streams
    """

    # Find common time range across all streams
    start_time = max(
        image_left_ts[0],
        image_right_ts[0],
        image_front_ts[0],
        qpos_left_ts[0],
        qpos_right_ts[0],
        epos_left_ts[0],
        epos_right_ts[0],
    )
    end_time = min(
        image_left_ts[-1],
        image_right_ts[-1],
        image_front_ts[-1],
        qpos_left_ts[-1],
        qpos_right_ts[-1],
        epos_left_ts[-1],
        epos_right_ts[-1],
    )

    aligned_indices = {
        "image_left_indices": [],
        "image_right_indices": [],
        "image_front_indices": [],
        "qpos_left_indices": [],
        "qpos_right_indices": [],
        "epos_left_indices": [],
        "epos_right_indices": [],
        "timestamps": [],
    }

    for i, t_img in enumerate(image_left_ts):
        # Check if this timestamp is within all streams' valid range
        if t_img < start_time or t_img > end_time:
            continue

        # Find nearest image_right timestamp using bisect
        idx_r = bisect.bisect_left(image_right_ts, t_img)
        if idx_r == 0:
            idx_r = 0
        elif idx_r >= len(image_right_ts):
            idx_r = len(image_right_ts) - 1
        else:
            time_diff_current = abs(image_right_ts[idx_r] - t_img)
            time_diff_prev = abs(image_right_ts[idx_r - 1] - t_img)
            idx_r = idx_r if time_diff_current < time_diff_prev else idx_r - 1
        t_r = image_right_ts[idx_r]

        # Find nearest image_front timestamp using bisect
        idx_f = bisect.bisect_left(image_front_ts, t_img)
        if idx_f == 0:
            idx_f = 0
        elif idx_f >= len(image_front_ts):
            idx_f = len(image_front_ts) - 1
        else:
            time_diff_current = abs(image_front_ts[idx_f] - t_img)
            time_diff_prev = abs(image_front_ts[idx_f - 1] - t_img)
            idx_f = idx_f if time_diff_current < time_diff_prev else idx_f - 1
        t_f = image_front_ts[idx_f]

        # Find nearest qpos_left index using bisect
        idx_ql = bisect.bisect_left(qpos_left_ts, t_img)
        if idx_ql == 0:
            idx_ql = 0
        elif idx_ql >= len(qpos_left_ts):
            idx_ql = len(qpos_left_ts) - 1
        else:
            time_diff_current = abs(qpos_left_ts[idx_ql] - t_img)
            time_diff_prev = abs(qpos_left_ts[idx_ql - 1] - t_img)
            idx_ql = idx_ql if time_diff_current < time_diff_prev else idx_ql - 1
        t_ql = qpos_left_ts[idx_ql]

        # Find nearest qpos_right index using bisect
        idx_qr = bisect.bisect_left(qpos_right_ts, t_img)
        if idx_qr == 0:
            idx_qr = 0
        elif idx_qr >= len(qpos_right_ts):
            idx_qr = len(qpos_right_ts) - 1
        else:
            time_diff_current = abs(qpos_right_ts[idx_qr] - t_img)
            time_diff_prev = abs(qpos_right_ts[idx_qr - 1] - t_img)
            idx_qr = idx_qr if time_diff_current < time_diff_prev else idx_qr - 1
        t_qr = qpos_right_ts[idx_qr]

        # Find nearest epos_left index using bisect
        idx_el = bisect.bisect_left(epos_left_ts, t_img)
        if idx_el == 0:
            idx_el = 0
        elif idx_el >= len(epos_left_ts):
            idx_el = len(epos_left_ts) - 1
        else:
            time_diff_current = abs(epos_left_ts[idx_el] - t_img)
            time_diff_prev = abs(epos_left_ts[idx_el - 1] - t_img)
            idx_el = idx_el if time_diff_current < time_diff_prev else idx_el - 1
        t_el = epos_left_ts[idx_el]

        # Find nearest epos_right index using bisect
        idx_er = bisect.bisect_left(epos_right_ts, t_img)
        if idx_er == 0:
            idx_er = 0
        elif idx_er >= len(epos_right_ts):
            idx_er = len(epos_right_ts) - 1
        else:
            time_diff_current = abs(epos_right_ts[idx_er] - t_img)
            time_diff_prev = abs(epos_right_ts[idx_er - 1] - t_img)
            idx_er = idx_er if time_diff_current < time_diff_prev else idx_er - 1
        t_er = epos_right_ts[idx_er]

        # Check if all streams are within time tolerance
        time_diffs = [
            abs(t_r - t_img),
            abs(t_f - t_img),
            abs(t_ql - t_img),
            abs(t_qr - t_img),
            abs(t_el - t_img),
            abs(t_er - t_img),
        ]

        if max(time_diffs) <= max_time_diff_ms:
            aligned_indices["image_left_indices"].append(i)
            aligned_indices["image_right_indices"].append(idx_r)
            aligned_indices["image_front_indices"].append(idx_f)
            aligned_indices["qpos_left_indices"].append(idx_ql)
            aligned_indices["qpos_right_indices"].append(idx_qr)
            aligned_indices["epos_left_indices"].append(idx_el)
            aligned_indices["epos_right_indices"].append(idx_er)
            aligned_indices["timestamps"].append(t_img)

    # Convert to numpy arrays
    for key in aligned_indices:
        aligned_indices[key] = np.array(aligned_indices[key])

    return aligned_indices


def align_sensor_data_with_interp(
    image_left_ts: np.ndarray,
    image_right_ts: np.ndarray,
    image_front_ts: np.ndarray,
    qpos_left_ts: np.ndarray,
    qpos_right_ts: np.ndarray,
    epos_left_ts: np.ndarray,
    epos_right_ts: np.ndarray,
    qpos_left: np.ndarray,
    qpos_right: np.ndarray,
    epos_left: np.ndarray,
    epos_right: np.ndarray,
    vel_left: np.ndarray = None,
    vel_right: np.ndarray = None,
    eff_left: np.ndarray = None,
    eff_right: np.ndarray = None,
    max_time_diff_ms: float = 16.0,
) -> Dict:
    """
    Align timestamps from sensor streams (3 cameras, 2 robot arms) to image stream.
    Interpolates joint positions, end-effector positions, velocities, and efforts to match image timestamps.

    Args:
        image_left_ts: timestamps for left camera (images at ~30Hz)
        image_right_ts: timestamps for right camera
        image_front_ts: timestamps for front camera
        qpos_left_ts: timestamps for left arm joints (200Hz)
        qpos_right_ts: timestamps for right arm joints (200Hz)
        epos_left_ts: timestamps for left arm end-effector (200Hz)
        epos_right_ts: timestamps for right arm end-effector (200Hz)
        qpos_left: joint positions for left arm (n_timesteps, n_joints)
        qpos_right: joint positions for right arm (n_timesteps, n_joints)
        epos_left: eef positions for left arm (n_timesteps, n_dof)
        epos_right: eef positions for right arm (n_timesteps, n_dof)
        vel_left: joint velocities for left arm (n_timesteps, n_joints)
        vel_right: joint velocities for right arm (n_timesteps, n_joints)
        eff_left: joint efforts/torques for left arm (n_timesteps, n_joints)
        eff_right: joint efforts/torques for right arm (n_timesteps, n_joints)
        max_time_diff_ms: maximum allowed time difference for alignment (milliseconds)

    Returns:
        Dictionary with aligned data including interpolated positions, velocities, efforts
    """

    # Note: vel_left/right and eff_left/right share timestamps with qpos_left/right_ts
    # So we use the same timestamps for interpolation

    # Find common time range across all streams
    start_time = max(
        image_left_ts[0],
        image_right_ts[0],
        image_front_ts[0],
        qpos_left_ts[0],
        qpos_right_ts[0],
        epos_left_ts[0],
        epos_right_ts[0],
    )
    end_time = min(
        image_left_ts[-1],
        image_right_ts[-1],
        image_front_ts[-1],
        qpos_left_ts[-1],
        qpos_right_ts[-1],
        epos_left_ts[-1],
        epos_right_ts[-1],
    )

    # Create interpolation functions for all data streams
    # qpos and vel/eff share timestamps
    qpos_left_interp = interp1d(
        qpos_left_ts,
        qpos_left,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    qpos_right_interp = interp1d(
        qpos_right_ts,
        qpos_right,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    vel_left_interp = interp1d(
        qpos_left_ts,
        vel_left,  # Same timestamps as qpos
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    vel_right_interp = interp1d(
        qpos_right_ts,
        vel_right,  # Same timestamps as qpos
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    eff_left_interp = interp1d(
        qpos_left_ts,
        eff_left,  # Same timestamps as qpos
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    eff_right_interp = interp1d(
        qpos_right_ts,
        eff_right,  # Same timestamps as qpos
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    # End-effector positions have their own timestamps
    epos_left_interp = interp1d(
        epos_left_ts,
        epos_left,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    epos_right_interp = interp1d(
        epos_right_ts,
        epos_right,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        axis=0,
    )

    aligned_data = {
        "image_left_indices": [],
        "image_right_indices": [],
        "image_front_indices": [],
        "timestamps": [],
        "qpos_left": [],
        "qpos_right": [],
        "epos_left": [],
        "epos_right": [],
        "vel_left": [],
        "vel_right": [],
        "eff_left": [],
        "eff_right": [],
    }

    for i, t_img in enumerate(image_left_ts):
        # Check if this timestamp is within all streams' valid range
        if t_img < start_time or t_img > end_time:
            continue

        # Find nearest image_right timestamp
        idx_r = np.argmin(np.abs(image_right_ts - t_img))
        t_r = image_right_ts[idx_r]

        # Find nearest image_front timestamp
        idx_f = np.argmin(np.abs(image_front_ts - t_img))
        t_f = image_front_ts[idx_f]

        # Check if all images are within time tolerance
        time_diff_r = abs(t_r - t_img)
        time_diff_f = abs(t_f - t_img)

        if time_diff_r <= max_time_diff_ms and time_diff_f <= max_time_diff_ms:
            # Interpolate all robot data to the image timestamp
            qpos_left_interpolated = qpos_left_interp(t_img)
            qpos_right_interpolated = qpos_right_interp(t_img)
            vel_left_interpolated = vel_left_interp(t_img)
            vel_right_interpolated = vel_right_interp(t_img)
            eff_left_interpolated = eff_left_interp(t_img)
            eff_right_interpolated = eff_right_interp(t_img)
            epos_left_interpolated = epos_left_interp(t_img)
            epos_right_interpolated = epos_right_interp(t_img)

            aligned_data["timestamps"].append(t_img)
            aligned_data["image_left_indices"].append(i)
            aligned_data["image_right_indices"].append(idx_r)
            aligned_data["image_front_indices"].append(idx_f)
            aligned_data["qpos_left"].append(qpos_left_interpolated)
            aligned_data["qpos_right"].append(qpos_right_interpolated)
            aligned_data["epos_left"].append(epos_left_interpolated)
            aligned_data["epos_right"].append(epos_right_interpolated)
            aligned_data["vel_left"].append(vel_left_interpolated)
            aligned_data["vel_right"].append(vel_right_interpolated)
            aligned_data["eff_left"].append(eff_left_interpolated)
            aligned_data["eff_right"].append(eff_right_interpolated)

    # Convert lists to arrays
    for k, v in aligned_data.items():
        aligned_data[k] = np.array(aligned_data[k])
    return aligned_data
