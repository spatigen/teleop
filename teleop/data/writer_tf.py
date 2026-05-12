import time
import cv2
import h5py
import time
import threading
import numpy as np


def save_data(args, timesteps, actions, eeposes, path):
    # |action|: max num of timesteps, |time_steps|: |actions| + 1
    w, h = args.width, args.height
    compress = args.compress
    data_size = len(actions)
    data_dict = {
        "/act/qpos": [],  # joint position
        "/act/qvel": [],  # joint velocity
        "/act/qeff": [],  # joint effort
        "/act/epos": [],  # end pose
        "/action": [],  # joint action
        "/eepose": [],  # end-pose action
    }
    # timestamps for image, depth, qpos, and epos
    ts_names = timesteps[0].observation["ts"].keys()
    for ts_name in ts_names:
        data_dict[f"/ts/{ts_name}"] = []

    for camera_name in args.camera_names:
        data_dict[f"/obs/image/{camera_name}"] = []
        if args.use_depth_image:
            data_dict[f"/obs/depth/{camera_name}"] = []

    while actions:
        ts = timesteps.pop(0)  # previous
        action = actions.pop(0)  # current
        eepose = eeposes.pop(0)  # current

        data_dict["/act/qpos"].append(ts.observation["qpos"])
        data_dict["/act/qvel"].append(ts.observation["qvel"])
        data_dict["/act/qeff"].append(ts.observation["qeff"])
        data_dict["/act/epos"].append(ts.observation["epos"])

        data_dict["/action"].append(action)
        data_dict["/eepose"].append(eepose)

        for k, v in ts.observation["ts"].items():
            if k in {"image", "depth"}:
                v = np.array(v[camera_name] for camera_name in args.camera_names)
            else:
                v = np.array(v["raw"])
            data_dict[f"/ts/{k}"].append(v)

        for camera_name in args.camera_names:
            data_dict[f"/obs/image/{camera_name}"].append(
                ts.observation["image"][camera_name]
            )
            if args.use_depth_image:
                data_dict[f"/obs/depth/{camera_name}"].append(
                    ts.observation["depth"][camera_name]
                )

    t0 = time.time()
    with h5py.File(f"{path}.h5", "w", rdcc_nbytes=1024**2 * 2) as root:
        root.attrs["compress"] = compress > 0
        obs = root.create_group("obs")
        image = obs.create_group("image")
        if compress > 0:  # image length
            _ = root.create_group("len").create_group("image")

        success, compressed = True, {}
        for camera_name in args.camera_names:
            if compress > 0:
                all_img, all_len = [], []
                key = f"/obs/image/{camera_name}"
                for img_old in data_dict[key]:
                    success, img_new = cv2.imencode(
                        ".jpg", img_old, [int(cv2.IMWRITE_JPEG_QUALITY), compress]
                    )
                    all_img.append(img_new)
                    all_len.append(len(img_new))
                compressed[key] = (all_img, all_len)

        for camera_name in args.camera_names:
            if compressed and success:
                key = f"/obs/image/{camera_name}"
                all_img, all_len = compressed[key]
                max_len = int(np.ceil(max(all_len) / 256) * 256)
                all_img = [
                    np.pad(img, (0, max_len - length))
                    for img, length in zip(all_img, all_len)
                ]

                data_dict[key] = all_img
                data_dict[f"/len/image/{camera_name}"] = all_len
                _ = root["/len/image"].create_dataset(
                    camera_name, (data_size,), dtype="int32"
                )
                _ = image.create_dataset(
                    camera_name,
                    (data_size, max_len),
                    dtype="uint8",
                    chunks=(1, max_len),
                )
            else:
                _ = image.create_dataset(
                    camera_name,
                    (data_size, h, w, 3),
                    dtype="uint8",
                    chunks=(1, h, w, 3),
                    compression="gzip",
                    compression_opts=4,
                )

        if args.use_depth_image:
            depth = obs.create_group("depth")
            for camera_name in args.camera_names:
                _ = depth.create_dataset(
                    camera_name,
                    (data_size, h, w),
                    dtype="uint16",
                    chunks=(1, h, w),
                    compression="gzip",
                    compression_opts=4,
                )

        act = root.create_group("act")
        _ = act.create_dataset("qpos", (data_size, 14))
        _ = act.create_dataset("qvel", (data_size, 14))
        _ = act.create_dataset("qeff", (data_size, 14))
        _ = act.create_dataset("epos", (data_size, 14))
        _ = root.create_dataset("action", (data_size, 14))
        _ = root.create_dataset("eepose", (data_size, 14))
        ts = root.create_group("ts")
        for ts_name in ts_names:
            N = len(args.camera_names) if ts_name in {"image", "depth"} else 2
            _ = ts.create_dataset(ts_name, (data_size, N), dtype="int64")

        for name, array in data_dict.items():
            root[name][...] = array
    print(f"\033[32m\nSaving: {time.time() - t0:.1f}s. {path} \033[0m\n")
