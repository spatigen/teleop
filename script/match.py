import os, sys, time
import traceback
import argparse
import h5py
import numpy as np

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from teleop.data import Message, H5Writer
from teleop.data import align_sensor_data_with_interp, align_sensor_data_with_nearest


def rearrange(
    episode_idx,
    root,
    aligned_dict,
    itype="raw",
    otype="align_v1",
    h=480,
    w=640,
    dh=480,
    dw=640,
    chunk_size=128,
    camera_names={},
    interp=False,
    mode="first",
):
    ipath = f"{root}/{itype}_{episode_idx:06d}.h5"
    opath = f"{root}/{otype}_{episode_idx:06d}.h5"
    with h5py.File(ipath, "r") as root:
        use_depth = "depth" in root["/obs/"]
        compress = root.attrs.get("compress", False)
        writer = H5Writer(
            opath,
            h=h,
            w=w,
            dh=dh,
            dw=dw,
            compress=compress,
            use_depth=use_depth,
            chunk_size=chunk_size,
            camera_names=camera_names,
        )
        try:
            align_group = defaultdict(list)
            camera_names = list(camera_names)  # ordered
            lor_camera_names = [
                cname for cname in camera_names if cname in {"left", "right"}
            ]
            for k1 in ["qpos", "epos", "image", "depth"]:
                for k2 in camera_names:
                    key = f"{k1}_{k2}"
                    key_indices = f"{key}_indices"
                    a = key in aligned_dict
                    b = key_indices in aligned_dict
                    if not ((key in aligned_dict) ^ (key_indices in aligned_dict)):
                        continue
                    if key in aligned_dict:
                        align_group[k1].append(aligned_dict[key])
                        if k1 == "qpos":  # corner cases associated with qpos
                            align_group["vel"].append(aligned_dict[f"vel_{k2}"])
                            align_group["eff"].append(aligned_dict[f"eff_{k2}"])
                    if key_indices in aligned_dict:
                        align_group[k1].append(aligned_dict[key_indices])

            for k, v in align_group.items():
                pass  # print(k, len(v), v[0].shape)

            for k, v in align_group.items():
                if k == "image" or k == "depth":
                    ts_batch, len_batch, data_batch = (
                        [],
                        [],
                        [[] for _ in range(len(v))],
                    )
                    for _, indices in enumerate(zip(*v)):
                        ts, lens, data = [[] for _ in range(3)]
                        for c, i in zip(camera_names, indices):
                            ts.append(root[f"/obs/{k}/{c}/ts"][i])
                            if not compress or k == "depth":
                                data.append(root[f"/obs/{k}/{c}/raw"][i])
                            else:  # compressed images
                                s = root[f"/obs/{k}/{c}/len"][:i].sum()
                                d = root[f"/obs/{k}/{c}/len"][i]
                                data.append(root[f"/obs/{k}/{c}/raw"][s : s + d])
                                lens.append(d)
                        ts_batch.append(np.array(ts))  # C
                        len_batch.append(np.array(lens))  # C
                        for i, d in enumerate(data):
                            data_batch[i].append(d)  # # l_1 + l_2 + ... + l_C
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(
                                    np.stack(ts_batch), len(v), axis=1
                                ),  # (C, |v|)
                                lens=np.split(
                                    np.stack(len_batch), len(v), axis=1
                                ),  # (C, |v|)
                                data=(
                                    [np.stack(d) for d in data_batch]  # (C, H, W, ...)
                                    if not compress or k == "depth"
                                    else [
                                        np.concatenate(d) for d in data_batch
                                    ]  # (2, l_1 + l_2 + ... + l_C)
                                ),
                            )
                            for i, cname in enumerate(camera_names):
                                writer.append(msg, k, cname, ichunk=i)
                            ts_batch, len_batch, data_batch = (
                                [],
                                [],
                                [[] for _ in range(len(v))],
                            )
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), len(v), axis=1),  # (C, 2)
                            lens=np.split(
                                np.stack(len_batch), len(v), axis=1
                            ),  # (C, 2)
                            data=(
                                [np.stack(d) for d in data_batch]  # (C, H, W, ...)
                                if not compress or k == "depth"
                                else [
                                    np.concatenate(d) for d in data_batch
                                ]  # (2, l_1 + l_2 + ... + l_C)
                            ),
                        )
                        for i, cname in enumerate(camera_names):
                            writer.append(msg, k, cname, ichunk=i)
                elif k == "qpos" and interp:
                    timestamps = aligned_dict["timestamps"]
                    eff, vel = align_group["eff"], align_group["vel"]
                    ts_batch, pos_batch, vel_batch, eff_batch = [[] for _ in range(4)]
                    for s, (l, r, el, er, vl, vr) in enumerate(
                        zip(v[0], v[1], eff[0], eff[1], vel[0], vel[1])
                    ):
                        ts_batch.append(np.array([timestamps[s]] * 2))  # 2
                        pos_batch.append(np.concatenate([l, r]))  # 2H
                        vel_batch.append(np.concatenate([vl, vr]))  # 2H
                        eff_batch.append(np.concatenate([el, er]))  # 2H
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                                qpos=np.split(
                                    np.stack(pos_batch), 2, axis=1
                                ),  # (C, 2H)
                                qvel=np.split(
                                    np.stack(vel_batch), 2, axis=1
                                ),  # (C, 2H)
                                qeff=np.split(
                                    np.stack(eff_batch), 2, axis=1
                                ),  # (C, 2H)
                            )
                            for i, cname in enumerate(lor_camera_names):
                                writer.append(msg, k, cname, ichunk=i)
                            ts_batch, pos_batch, vel_batch, eff_batch = [
                                [] for _ in range(4)
                            ]
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            qpos=np.split(np.stack(pos_batch), 2, axis=1),  # (C, 2H)
                            qvel=np.split(np.stack(vel_batch), 2, axis=1),  # (C, 2H)
                            qeff=np.split(np.stack(eff_batch), 2, axis=1),  # (C, 2H)
                        )
                        for i, cname in enumerate(lor_camera_names):
                            writer.append(msg, k, cname, ichunk=i)
                elif k == "epos" and interp:
                    timestamps = aligned_dict["timestamps"]
                    ts_batch, pos_batch = [[] for _ in range(2)]
                    for s, (l, r) in enumerate(zip(v[0], v[1])):
                        ts_batch.append(np.array([timestamps[s]] * 2))  # 2
                        pos_batch.append(np.concatenate([l, r]))  # 2H
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                                epos=np.split(
                                    np.stack(pos_batch), 2, axis=1
                                ),  # (C, 2H)
                            )
                            for i, cname in enumerate(lor_camera_names):
                                writer.append(msg, k, cname, ichunk=i)
                            ts_batch, pos_batch, vel_batch, eff_batch = [
                                [] for _ in range(4)
                            ]
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            epos=np.split(np.stack(pos_batch), 2, axis=1),  # (C, 2H)
                        )
                        for i, cname in enumerate(lor_camera_names):
                            writer.append(msg, k, cname, ichunk=i)
                elif k == "qpos":
                    ts_batch, pos_batch, vel_batch, eff_batch = [[] for _ in range(4)]
                    for _, (l, r) in enumerate(zip(*v)):
                        ts, pos, vel, eff = [[] for _ in range(4)]
                        for c, i in zip(lor_camera_names, [l, r]):
                            ts.append(root[f"/act/{k}/{c}/ts"][i])
                            pos.append(root[f"/act/{k}/{c}/raw"][i])
                            vel.append(root[f"/act/{k}/{c}/vel"][i])
                            eff.append(root[f"/act/{k}/{c}/eff"][i])
                        ts_batch.append(np.array(ts))  # 2
                        pos_batch.append(np.concatenate(pos))  # 2H
                        vel_batch.append(np.concatenate(vel))  # 2H
                        eff_batch.append(np.concatenate(eff))  # 2H
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                                qpos=np.split(
                                    np.stack(pos_batch), 2, axis=1
                                ),  # (C, 2H)
                                qvel=np.split(
                                    np.stack(vel_batch), 2, axis=1
                                ),  # (C, 2H)
                                qeff=np.split(
                                    np.stack(eff_batch), 2, axis=1
                                ),  # (C, 2H)
                            )
                            for i, cname in enumerate(lor_camera_names):
                                writer.append(msg, k, cname, ichunk=i)
                            ts_batch, pos_batch, vel_batch, eff_batch = [
                                [] for _ in range(4)
                            ]
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            qpos=np.split(np.stack(pos_batch), 2, axis=1),  # (C, 2H)
                            qvel=np.split(np.stack(vel_batch), 2, axis=1),  # (C, 2H)
                            qeff=np.split(np.stack(eff_batch), 2, axis=1),  # (C, 2H)
                        )
                        for i, cname in enumerate(lor_camera_names):
                            writer.append(msg, k, cname, ichunk=i)
                elif k == "epos":
                    ts_batch, pos_batch = [[] for _ in range(2)]
                    for _, (l, r) in enumerate(zip(*v)):
                        ts, pos = [[] for _ in range(2)]
                        for c, i in zip(lor_camera_names, [l, r]):
                            ts.append(root[f"/act/{k}/{c}/ts"][i])
                            pos.append(root[f"/act/{k}/{c}/raw"][i])
                        ts_batch.append(np.array(ts))  # 2
                        pos_batch.append(np.concatenate(pos))  # 2H
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                                epos=np.split(
                                    np.stack(pos_batch), 2, axis=1
                                ),  # (C, 2H)
                            )
                            for i, cname in enumerate(lor_camera_names):
                                writer.append(msg, k, cname, ichunk=i)
                            ts_batch, pos_batch = [[] for _ in range(2)]
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            epos=np.split(np.stack(pos_batch), 2, axis=1),  # (C, 2H)
                        )
                        for i, cname in enumerate(lor_camera_names):
                            writer.append(msg, k, cname, ichunk=i)
        except Exception as e:
            traceback.print_exc()
            writer.close()
        writer.close()
    return


def offline_align(
    episode_idx, root, itype="raw", base="image", interp=True, max_time_diff_ms=25
):
    data_dict = {"image_ts": {}, "depth_ts": {}}

    fpath = f"{root}/{itype}_{episode_idx:06d}.h5"
    with h5py.File(f"{fpath}", "r") as root:
        camera_names = set(root["/obs/image"].keys())
        for k1 in ["qpos", "epos", "image", "depth"]:
            if k1 == "qpos":
                data = root["/act/qpos"]
            elif k1 == "epos":
                data = root["/act/epos"]
            elif k1 == "image":
                data = root["/obs/image"]
            elif k1 == "depth" and k1 in root["/obs"]:
                data = root["/obs/depth"]
            else:
                continue
            for k2 in camera_names:
                if k1 in {"qpos", "epos"} and k2 not in {"left", "right"}:
                    continue  # front arm? not such a thing
                if k1 in {"image", "depth"}:
                    data_dict[f"{k1}_ts"][k2] = (
                        data[f"{k2}"]["ts"][()] / 1e6
                    )  # nanoseconds to milliseconds
                else:
                    data_dict[f"{k1}_{k2}_ts"] = (
                        data[f"{k2}"]["ts"][()] / 1e6
                    )  # nanoseconds to milliseconds
                if k1 in ["qpos", "epos"]:  # extract q/e-pos
                    data_dict[f"{k1}_{k2}"] = data[f"{k2}"]["raw"][()]
                    if k1 == "qpos":
                        data_dict[f"vel_{k2}"] = data[f"{k2}"]["vel"][()]
                        data_dict[f"eff_{k2}"] = data[f"{k2}"]["eff"][()]
    new_shapes = {
        k: {kk: vv.shape for kk, vv in v.items()} if isinstance(v, dict) else v.shape
        for k, v in data_dict.items()
    }
    if interp:  # would interpolate qpos/epos/vel/eff
        aligned_dict = align_sensor_data_with_interp(
            max_time_diff_ms=max_time_diff_ms, camera_names=camera_names, **data_dict
        )
    else:
        aligned_dict = align_sensor_data_with_nearest(
            max_time_diff_ms=max_time_diff_ms, camera_names=camera_names, **data_dict
        )
    old_shapes = {k: v.shape for k, v in aligned_dict.items()}
    print(f"B: {new_shapes}\nE: {old_shapes}")
    return aligned_dict, camera_names


def main():
    parser = argparse.ArgumentParser(
        description="Visualizes the HDF5 dataset using Rerun."
    )

    parser.add_argument(
        "--root", required=False, type=Path, default="/home/agilex/data"
    )
    parser.add_argument("--task", required=True, type=str)
    parser.add_argument(
        "--mode",
        type=str,
        help="matching mode.",
        default="first",
        required=False,
    )
    parser.add_argument(
        "--itype",
        type=str,
        help="input file name prefix.",
        default="raw",
        required=False,
    )
    parser.add_argument(
        "--otype",
        type=str,
        help="output file name prefix.",
        default="align",
        required=True,
    )
    parser.add_argument(
        "--episode_idx",
        action="store",
        type=int,
        help="episode index.",
        default=0,
        required=True,
    )
    parser.add_argument(
        "--interp",
        action="store",
        type=bool,
        help="interp",
        default=False,
        required=False,
    )
    parser.add_argument(
        "--max_time_diff_ms",
        type=int,
        help="max_time_diff_ms",
        default=25,
        required=False,
    )

    args = parser.parse_args()
    args.mode = "interp" if args.interp else "nearest"

    root = f"{args.root}/{args.task}"
    aligned_dict, camera_names = offline_align(
        args.episode_idx,
        root,
        itype=args.itype,
        interp=args.interp,
        max_time_diff_ms=args.max_time_diff_ms,
    )
    rearrange(
        args.episode_idx,
        root,
        aligned_dict,
        itype=args.itype,
        otype=f"{args.otype}_{args.mode}",
        camera_names=camera_names,
        interp=args.interp,
        dh=400,
    )


if __name__ == "__main__":
    main()
