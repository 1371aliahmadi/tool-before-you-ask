"""Video at half speed: hand from above (left), robot (right), the four probabilities (below).
Until the phone videos exist, the hand on the left is the SIMULATED one, and the video says so."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import json
import sys
from pathlib import Path

import imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E, guess, reaches as R, scene
from toolhelper.belief import go_limit
from toolhelper.robot import Robot

ROOT = Path(__file__).parents[1]
FPS, SLOW = 30, 2           # 2 = half speed
W, H, TOP, STRIP = 1280, 720, 500, 44
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"
font = lambda size, bold=False: ImageFont.truetype(str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)
F16, F20, F24, F36 = font(16), font(20), font(24, True), font(36, True)
RGB = [tuple(int(255 * v) for v in c[:3]) for c in scene.COLORS]
INK, SOFT, PAPER = (35, 38, 42), (120, 124, 130), (247, 247, 245)
LABEL = {"A": "Robot A: waits until the hand has arrived", "B": "Robot B: goes with its first guess", "C": "Robot C: wait, get ready or go"}


def left_view(d, reach, track, k):
    """Table from above; the person sits at the bottom."""
    px = lambda p: (320 + p[1] * 1000, 85 + (p[0] - 0.80) * 800)
    d.rectangle([0, STRIP, 639, TOP - 1], fill=(233, 226, 214))
    for i, p in enumerate(reach.parts):
        x, y = px(p)
        d.rectangle([x - 20, y - 20, x + 20, y + 20], fill=RGB[i])
    pts = [px(p) for p in track[:k + 1]]
    if len(pts) > 1:
        d.line(pts, fill=INK, width=3)
    x, y = px(track[k])
    d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(222, 171, 140), outline=INK, width=2)
    d.text((16, TOP - 34), "simulated hand, seen from above (camera noise 4 mm)", font=F16, fill=INK)


def main():
    c = json.load(open(ROOT / "results/step2_costs.json"))
    limit = go_limit(c["saved"], c["lost"])
    model = scene.build(E.default_holder()).compile()
    robot, net = Robot(model), guess.load(ROOT / "results/gru.pt")
    ren = mujoco.Renderer(model, TOP - STRIP, 640)
    out = imageio.get_writer(ROOT / "video/tool_helper.mp4", fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    rs, tracks, priors = E.make_runs("random", 100, 2000)       # the reaches of step 3, random work order
    changed = next(i for i, r in enumerate(rs) if np.isfinite(r.t_switch))
    wrong_b = next(i for i, r in enumerate(rs) if np.isinf(r.t_switch) and i > 1 and
                   E.run(robot, r, tracks[i], priors[i], net, E.Policy("B"))["wrong_fetch"])
    shots = [(0, "C", "a normal reach"), (changed, "C", "the person changes their mind"),
             (wrong_b, "A", "same reach, three robots"), (wrong_b, "B", "same reach, three robots"), (wrong_b, "C", "same reach, three robots")]
    n = 0

    def write(img, times=1):
        nonlocal n
        for _ in range(times):
            out.append_data(np.asarray(img))
            n += 1

    def card(lines, seconds):
        img = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(img)
        for i, t in enumerate(lines):
            d.text((90, 210 + 56 * i - (20 if i == 0 else 0)), t, font=F36 if i == 0 else F24 if i == 1 else F20, fill=INK if i < 2 else SOFT)
        write(img, int(seconds * FPS))

    card(["The right tool before you ask", "A robot watches a hand, guesses the next part and brings its tool",
          "Simulated hand and simulated robot (MuJoCo). Shown at half speed."], 4)
    for i, kind, title in shots:
        reach, step, last = rs[i], 0, None

        def frame(rob, t, belief, rate):
            nonlocal step, last
            if t * FPS * SLOW < step:
                return
            step += 1
            img = Image.new("RGB", (W, H), PAPER)
            d = ImageDraw.Draw(img)
            left_view(d, reach, tracks[i], int(t * R.RATE))
            ren.update_scene(rob.d, "view")
            img.paste(Image.fromarray(ren.render()), (640, STRIP))
            d.text((660, 10), f"{LABEL[kind]}", font=F20, fill=INK)
            d.text((16, 10), title, font=F20, fill=INK)
            arrived = t > reach.arrive
            what = ("bringing tool" if rob.goal is not None else "getting ready" if rob.path is not None else "waiting")
            d.text((660, TOP - 34), f"{t - reach.onset:+.2f} s", font=F20, fill=INK)
            d.text((1010, TOP + 24), what, font=F24, fill=INK)
            if rob.goal is not None:
                d.rectangle([1010, TOP + 62, 1034, TOP + 86], fill=RGB[rob.goal])
                d.text((1046, TOP + 62), scene.TOOLS[rob.goal].replace("_", " "), font=F20, fill=INK)
            if rate < 0.99 and rob.path is not None:
                d.text((1010, TOP + 100), "slowed: hand is near", font=F20, fill=(180, 60, 30))
            p = np.eye(4)[reach.target] if arrived and rob.goal == reach.target else belief
            for j in range(4):
                y = TOP + 24 + j * 44
                d.text((24, y + 2), scene.TOOLS[j].replace("_", " "), font=F20, fill=INK)
                d.rectangle([180, y, 180 + 700, y + 28], fill=(228, 228, 225))
                d.rectangle([180, y, 180 + int(700 * p[j]), y + 28], fill=RGB[j])
                d.text((900, y + 2), f"{100 * p[j]:.0f}%", font=F20, fill=INK)
            if kind == "C":
                x = 180 + int(700 * limit)
                d.line([x, TOP + 16, x, TOP + 192], fill=INK, width=2)
                d.text((x + 6, TOP + 192), f"go above {100 * limit:.0f}%", font=F16, fill=INK)
            last = img
            write(img)

        E.run(robot, reach, tracks[i], priors[i], net, E.Policy(kind, limit), frame)
        d = ImageDraw.Draw(last)
        t = robot.d.time - reach.onset
        d.rectangle([660, 60, 1010, 104], fill=(255, 255, 255))
        d.text((672, 70), f"tool is there after {t:.2f} s", font=F20, fill=INK)
        write(last, int(1.6 * FPS))
        print(i, kind, title, round(t, 2), "frames", n)
    import csv
    rows = list(csv.DictReader(open(ROOT / "results/step3_raw.csv")))
    mean = lambda o, k: np.mean([float(r["time"]) for r in rows if r["order"] == o and r["robot"] == k and r["factor"] == "1"])
    left = 60 * FPS - n
    card(["Mean time until the tool is there (100 runs each)", "",
          "random work order:   A {:.2f} s    B {:.2f} s    C {:.2f} s".format(*(mean("random", k) for k in "ABC")),
          "fixed work order:    A {:.2f} s    B {:.2f} s    C {:.2f} s".format(*(mean("fixed", k) for k in "ABC")),
          "Known ideas, small own setup. Simulation only."], max(left / FPS, 4))
    out.close()
    print("seconds", n / FPS)


if __name__ == "__main__":
    main()
