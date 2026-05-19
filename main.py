import os
import traceback

from teleop.util import *
from teleop.data import *
from teleop.read import *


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
        traceback.print_exc()
        close_operator(operator)


if __name__ == "__main__":
    main()

# python teleop.py --root ~/data --ts_max 500 --episode_idx 0
