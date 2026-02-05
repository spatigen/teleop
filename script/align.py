import os, sys, time
import traceback
import argparse
import h5py

import numpy as np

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


def subalign(list1, list2, ts1, ts2, mode="first"):
    if mode == "first":
        return list1[0], list2[0]
    elif mode == "last":
        return list1[-1], list2[-1]
    elif mode == "middle":
        return list1[len(list1) // 2], list2[len(list2) // 2]
    elif mode == "nearest":
        idx1, idx2, diff = 0, 0, float("inf")
        for v1 in list1:
            for v2 in list2:
                diff_ = np.abs(ts1[v1] - ts2[v2])
                if diff_ < diff:
                    diff = diff_
                    idx1, idx2 = v1, v2
        return idx1, idx2
    else:
        raise ValueError(f"unknown mode {mode}")


def rearrange(
    episode_idx,
    root,
    align_dict,
    itype="raw",
    otype="align_v1",
    h=480,
    w=640,
    dh=480,
    dw=640,
    chunk_size=128,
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
        )
        try:
            # group left & right
            align_group = defaultdict(list)
            for k1 in ["qpos", "epos", "image", "depth"]:
                for k2 in ["left", "right"]:
                    key = f"{k1}_{k2}"
                    if key not in align_dict:
                        continue
                    align_group[k1].append(align_dict[key])
            assert all(len(v) == 2 for k, v in align_group.items())

            for k, v in align_group.items():
                if k == "image" or k == "depth":
                    ts_batch, len_batch, data_batch = (
                        [],
                        [],
                        [[] for _ in range(len(v))],
                    )
                    for _, (l, r) in enumerate(zip(v[0], v[1])):
                        # l, r = l[0], r[0]  # TODO
                        l, r = subalign(
                            l,
                            r,
                            root[f"/obs/{k}/left/ts"],
                            root[f"/obs/{k}/right/ts"],
                            mode,
                        )
                        ts, lens, data = [[] for _ in range(3)]
                        for c, i in zip(["left", "right"], [l, r]):
                            ts.append(root[f"/obs/{k}/{c}/ts"][i])
                            if not compress or k == "depth":
                                data.append(root[f"/obs/{k}/{c}/raw"][i])
                            else:  # compressed images
                                s = root[f"/obs/{k}/{c}/len"][:i].sum()
                                d = root[f"/obs/{k}/{c}/len"][i]
                                data.append(root[f"/obs/{k}/{c}/raw"][s : s + d])
                                lens.append(d)
                        ts_batch.append(np.array(ts))  # 2
                        len_batch.append(np.array(lens))  # 2
                        for i, d in enumerate(data):
                            data_batch[i].append(d)  # l_1 + l_2 + ... + l_C
                        if len(ts_batch) == chunk_size:
                            msg = Message(
                                ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                                lens=np.split(np.stack(len_batch), 2, axis=1),  # (C, 2)
                                data=(
                                    [np.stack(d) for d in data_batch]  # (C, H, W, ...)
                                    if not compress or k == "depth"
                                    else [
                                        np.concatenate(d) for d in data_batch
                                    ]  # (2, l_1 + l_2 + ... + l_C)
                                ),
                            )
                            writer.append(msg, k, "left", ichunk=0)
                            writer.append(msg, k, "right", ichunk=1)
                            ts_batch, len_batch, data_batch = (
                                [],
                                [],
                                [[] for _ in range(len(v))],
                            )
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            lens=np.split(np.stack(len_batch), 2, axis=1),  # (C, 2)
                            data=(
                                [np.stack(d) for d in data_batch]  # (C, H, W, ...)
                                if not compress or k == "depth"
                                else [
                                    np.concatenate(d) for d in data_batch
                                ]  # (2, l_1 + l_2 + ... + l_C)
                            ),
                        )
                        writer.append(msg, k, "left", ichunk=0)
                        writer.append(msg, k, "right", ichunk=1)
                elif k == "qpos":
                    ts_batch, pos_batch, vel_batch, eff_batch = [[] for _ in range(4)]
                    for _, (l, r) in enumerate(zip(v[0], v[1])):
                        # l, r = l[0], r[0]  # TODO
                        l, r = subalign(
                            l,
                            r,
                            root[f"/act/{k}/left/ts"],
                            root[f"/act/{k}/right/ts"],
                            mode,
                        )
                        ts, pos, vel, eff = [[] for _ in range(4)]
                        for c, i in zip(["left", "right"], [l, r]):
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
                            writer.append(msg, k, "left", ichunk=0)
                            writer.append(msg, k, "right", ichunk=1)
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
                        writer.append(msg, k, "left", ichunk=0)
                        writer.append(msg, k, "right", ichunk=1)
                elif k == "epos":
                    ts_batch, pos_batch = [[] for _ in range(2)]
                    for _, (l, r) in enumerate(zip(v[0], v[1])):
                        # l, r = l[0], r[0]  # TODO
                        l, r = subalign(
                            l,
                            r,
                            root[f"/act/{k}/left/ts"],
                            root[f"/act/{k}/right/ts"],
                            mode,
                        )
                        ts, pos = [[] for _ in range(2)]
                        for c, i in zip(["left", "right"], [l, r]):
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
                            writer.append(msg, k, "left", ichunk=0)
                            writer.append(msg, k, "right", ichunk=1)
                            ts_batch, pos_batch = [[] for _ in range(2)]
                    if len(ts_batch) > 0:
                        msg = Message(
                            ts=np.split(np.stack(ts_batch), 2, axis=1),  # (C, 2)
                            epos=np.split(np.stack(pos_batch), 2, axis=1),  # (C, 2H)
                        )
                        writer.append(msg, k, "left", ichunk=0)
                        writer.append(msg, k, "right", ichunk=1)
        except Exception as e:
            traceback.print_exc()
            writer.close()
        writer.close()
    return


def nearest_range(ts_ref, ts):
    avg_diff = (ts_ref[1:] - ts_ref[:-1]).mean()  # fake final obs
    ts_ref = np.concatenate((ts_ref[0:1] - avg_diff, ts_ref, ts_ref[-2:-1] + avg_diff))

    s, l, rets = 0, ts.shape[0], []
    for i, ref in enumerate(ts_ref[:-1]):
        if i < 1:  # 1 ... L / L + 2
            continue
        ids = []
        ref_prev = ts_ref[i - 1]
        ref_next = ts_ref[i + 1]
        for k in range(s, l):
            v = ts[k]
            if v < (ref + ref_prev) / 2:
                continue
            elif v < (ref + ref_next) / 2:
                ids.append(k)
            else:
                s = k
                break
        rets.append(ids)

    success = True
    ls = np.array([len(x) for x in rets])
    if (ls == 0).sum() > 0:  # eliminate unmatched
        print(f"|0|={(ls == 0).sum()} |>0|={(ls > 1).sum()} AVG={ls.mean()}")
        rets.insert(0, [])  # ease previous and next access
        for i in range(1, len(rets)):
            x = rets[i]
            if x:  # not empty
                continue
            if rets[i - 1]:  # pre nearest
                x.append(rets[i - 1][-1])
            else:  # next nearest
                found = False
                for k in range(i + 1, len(rets)):
                    if rets[k]:
                        x.append(rets[k][0])
                        found = True
                        break
                if not found:  # rarely
                    success = False
        rets = rets[1:]
    return rets, success


def offline_align(episode_idx, root, itype="raw", base="image"):
    fpath = f"{root}/{itype}_{episode_idx:06d}.h5"

    ts_dict = {}
    with h5py.File(f"{fpath}", "r") as root:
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
            for k2 in ["left", "right"]:
                ts_dict[f"{k1}_{k2}"] = data[f"{k2}"]["ts"][()]

    # matching
    camera_base = (
        "left" if len(ts_dict["image_left"]) <= len(ts_dict["image_right"]) else "right"
    )  # find the shorter sequence
    align_dict = {}
    ref_key = f"{base}_{camera_base}"
    for k, v in ts_dict.items():
        if k != ref_key:  # k == "image_left": #
            reference = ts_dict[ref_key]
            rets, success = nearest_range(reference, v)
            # print(k, reference.shape, v.shape, success)
            align_dict[k] = rets
        else:
            align_dict[k] = [[i] for i in range(len(reference))]
            continue  # todo
        # break
    return ts_dict, align_dict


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
        default="align_v0",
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
    args = parser.parse_args()

    root = f"{args.root}/{args.task}"
    _, align_dict = offline_align(args.episode_idx, root, itype=args.itype)
    rearrange(
        args.episode_idx,
        root,
        align_dict,
        itype=args.itype,
        otype=f"{args.otype}_{args.mode}",
        dh=400,
    )


if __name__ == "__main__":
    main()
