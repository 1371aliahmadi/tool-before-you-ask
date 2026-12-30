"""System test and delay measurement: start all nodes, record a bag, check that the right tool arrives.
Usage (after `source ros2_ws/env.sh`):  python ros2_ws/run_once.py [first seed] [number of runs]"""
import json
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]


def read_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    out = {k: [] for k in types}
    while r.has_next():
        topic, raw, t = r.read_next()
        out[topic].append((t * 1e-9, deserialize_message(raw, types[topic])))
    return out


def one(seed, bag):
    shutil.rmtree(bag, ignore_errors=True)
    p = subprocess.Popen(["ros2", "launch", "tool_nodes", "tool_helper.launch.py", f"seed:={seed}", "record:=true", f"bag:={bag}"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    log, t0 = "", time.time()
    import threading
    lines = []
    threading.Thread(target=lambda: [lines.append(x) for x in p.stdout], daemon=True).start()
    while time.time() - t0 < 45 and "is there; delay" not in log:
        time.sleep(0.2)
        log = "".join(lines)
    time.sleep(0.5)
    p.send_signal(signal.SIGINT)        # only the launch we started; it stops its own nodes
    p.wait(15)
    log = "".join(lines)
    target, tool = re.search(r"true target: (\d)", log), re.search(r"tool (\d) is there", log)
    assert target and tool, log[-3000:]
    data = read_bag(bag)
    st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    # delay on the clock of the recorder: command received minus time stamp of the hand position it is based on
    d = [1000 * (t - st(m)) for t, m in data["/joint_command"] if m.header.frame_id == "from_hand"]
    s = [1000 * (t - st(m)) for t, m in data["/speed_scale"] if m.header.frame_id]
    first = {}
    for t, m in data["/speed_scale"]:
        if m.header.frame_id:
            first.setdefault(st(m), t)
    s = [1000 * (t - k) for k, t in first.items()]
    return dict(seed=seed, target=int(target[1]), tool=int(tool[1]), command_delay_ms=d, safety_delay_ms=s,
                late=int(re.search(r"late ticks (\d+)", log)[1]), gap=min(m.gap for _, m in data["/speed_scale"] if m.header.frame_id))


if __name__ == "__main__":
    a, n = (int(x) for x in (sys.argv[1:] + ["0", "5"][len(sys.argv) - 1:]))
    runs = []
    for seed in range(a, a + n):
        r = one(seed, ROOT / "results/bag" if seed == a else Path(tempfile.gettempdir()) / f"toolhelper_bag_{seed}")
        runs.append(r)
        print({k: (v if not isinstance(v, list) else round(float(np.median(v)), 2)) for k, v in r.items()}, flush=True)
        assert r["tool"] == r["target"]
        if seed != a:
            shutil.rmtree(Path(tempfile.gettempdir()) / f"toolhelper_bag_{seed}")
    q = lambda k: np.percentile(np.concatenate([r[k] for r in runs]), [50, 95, 100]).round(2).tolist()
    out = {"runs": runs, "hand_to_command_ms_median_p95_max": q("command_delay_ms"), "hand_to_speed_limit_ms_median_p95_max": q("safety_delay_ms")}
    json.dump(out, open(ROOT / "results/step5_delay.json", "w"))
    print({k: v for k, v in out.items() if k != "runs"}, "samples:", sum(len(r["command_delay_ms"]) for r in runs))
