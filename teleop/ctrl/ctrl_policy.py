import json_numpy
import argparse
import requests
import logging
import numpy as np

from PIL import Image
from typing import Dict, Optional, Tuple, Any


class Policy:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._uri = f"http://{host}:{port}"
        self._headers = {"headers": {"Content-Type": "application/json"}, "timeout": 10}

    def infer(self, *args, **keargs) -> requests.Response:
        raise NotImplementedError

    def pre_process(self, data) -> Any:
        return data

    def post_process(self, data) -> Any:
        return data


class PiperPolicy(Policy):

    camera_key_mapping = {
        "left": "left_cam",
        "right": "right_cam",
        "front": "ego_cam",
        "back": "top_cam",
    }

    def _infer(self, data: dict = {}, ping: bool = False) -> requests.Response:
        """Send dict data to /test or /act endpoint"""
        try:
            if not ping:
                encoded = json_numpy.dumps(data)
                response = requests.post(
                    f"{self._uri}/act", data=encoded.encode("utf-8"), **self._headers
                )
            else:
                response = requests.get(f"{self._uri}/test", **self._headers)
            return response
        except Exception as e:
            logging.error(f"{e}")

    def infer(
        self,
        args,
        data: dict = None,
        ping: bool = False,
        image_dict: dict = None,
        depth_dict: dict = None,
        pre_action: np.ndarray = None,
        puppet_arm_l: np.ndarray = None,
        puppet_arm_r: np.ndarray = None,
        instruction: str = None,
        num_flow_step: int = None,
    ) -> requests.Response:
        if data is not None:
            return self._infer(data=data, ping=ping)

        robot_state = pre_action

        if robot_state is None:
            robot_state = np.concatenate(
                (np.array(puppet_arm_l.position), np.array(puppet_arm_r.position)),
                axis=0,
            )

        data = {
            "cameras": {self.camera_key_mapping[k]: v for k, v in image_dict.items()},
            "instruction": (instruction or args.instruction),
            "num_steps": (num_flow_step or args.num_flow_step),
            "state": robot_state,
        }

        response = self._infer(data=data, ping=False)
        response = json_numpy.loads(response.content)

        dt_ms = response["dt_ms"]
        actions = response["actions"]
        if actions.ndim == 2:
            response["actions"] = actions[None]
        print(f"Actions: {actions} {actions.shape}\nTime delta (ms): {dt_ms}")
        return response
