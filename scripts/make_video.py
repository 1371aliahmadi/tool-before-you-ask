"""Video at half speed: hand from above (left), robot (right), the four probabilities (below).
Most shots replay REAL hand movements of test people (public data set, step 7). One shot, the change of mind, is a
SIMULATED hand, because nobody changes their mind in the data set. Every shot says which one it is."""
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

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import step7_replay as S7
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


def left_view(d, reach, track, k, k0, real_hand):
    """Table from above; the person sits at the bottom."""
    px = lambda p: (320 + p[1] * 1000, 85 + (p[0] - 0.80) * 800)
    d.rectangle([0, STRIP, 639, TOP - 1], fill=(233, 226, 214))
    for i, p in enumerate(reach.parts):
        x, y = px(p)
        d.rectangle([x - 20, y - 20, x + 20, y + 20], fill=RGB[i])
    pts = [px(p) for p in track[k0:k + 1]]
    if len(pts) > 1:
        d.line(pts, fill=INK, width=3)
    x, y = px(track[k])
    d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(222, 171, 140), outline=INK, width=2)
    d.text((16, TOP - 34), ("REAL hand movement (public data set)" if real_hand else "SIMULATED hand") + ", from above, 4 mm noise added", font=F16, fill=INK)


def main():
    c = json.load(open(ROOT / "results/step2_costs.json"))
    limit = go_limit(c["saved"], c["lost"])
    model = scene.build(E.default_holder()).compile()
    robot, net = Robot(model), guess.load(ROOT / "results/gru.pt")
    ren = mujoco.Renderer(model, TOP - STRIP, 640)
    out = imageio.get_writer(ROOT / "video/tool_helper.mp4", fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    net7 = guess.load(ROOT / "results/step7_gru_p0.pt")
    import csv
    raw = list(csv.DictReader(open(ROOT / "results/step7_replay_raw.csv")))
    moves, mtracks = S7.movements(S7.SPLIT["test"])
    # chosen by rule: first movement of the first and of the last test person, and the first one where B fetched a wrong tool
    first, other = 0, next(i for i, m in enumerate(moves) if m.person == S7.SPLIT["test"][-1])
    bad = next(r for r in raw if r["robot"] == "B" and r["people"] == "0" and int(r["wrong_fetch"]))
    wrong = next(i for i, m in enumerate(moves) if (m.person, m.rec) == (int(bad["person"]), int(bad["rec"])))
    rs, tracks, priors = E.make_runs("random", 100, 2000)       # simulated reaches of step 3
    changed = next(i for i, r in enumerate(rs) if np.isfinite(r.t_switch))
    flat = np.full(4, 0.25)
    real_shot = lambda i, kind, title: (moves[i], mtracks[i], flat, net7, kind, title, True)
    shots = [real_shot(first, "C", f"a normal reach, person {moves[first].person}"), real_shot(other, "C", f"another person, person {moves[other].person}"),
             (rs[changed], tracks[changed], priors[changed], net, "C", "the person changes their mind", False)]
    shots += [real_shot(wrong, k, "same movement, three robots") for k in "ABC"]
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
          "Real hand movements from a public data set (one shot: simulated hand), simulated robot (MuJoCo). Half speed.",
          "Hand data: Ruhr Hand Motion Catalog, Sziburis et al. 2025, CC BY 4.0, turned, moved, noise added"], 4)
    for reach, track, prior, brain, kind, title, real_hand in shots:
        begin = max(reach.onset - 0.4, 0)           # recordings start with seconds of rest: not shown
        step, last = int(begin * FPS * SLOW), None

        def frame(rob, t, belief, rate):
            nonlocal step, last
            if t * FPS * SLOW < step:
                return
            step += 1
            img = Image.new("RGB", (W, H), PAPER)
            d = ImageDraw.Draw(img)
            left_view(d, reach, track, int(t * R.RATE), int(begin * R.RATE), real_hand)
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

        E.run(robot, reach, track, prior, brain, E.Policy(kind, limit), frame)
        d = ImageDraw.Draw(last)
        t = robot.d.time - reach.onset
        d.rectangle([660, 60, 1010, 104], fill=(255, 255, 255))
        d.text((672, 70), f"tool is there after {t:.2f} s", font=F20, fill=INK)
        write(last, int(1.2 * FPS))
        print(kind, title, round(t, 2), "frames", n)
    rows = list(csv.DictReader(open(ROOT / "results/step3_raw.csv")))
    mean = lambda o, k: np.mean([float(r["time"]) for r in rows if r["order"] == o and r["robot"] == k and r["factor"] == "1"])

    def mean7(k):       # mean per person first, as in the table of step 7
        g = {}
        for r in raw:
            if r["robot"] == k and r["people"] == "0":
                g.setdefault(r["person"], []).append(float(r["time"]))
        return np.mean([np.mean(v) for v in g.values()])
    left = 60 * FPS - n
    card(["Mean time until the tool is there", "",
          "real hands, 15 people, 575 movements:   A {:.2f} s    B {:.2f} s    C {:.2f} s".format(*(mean7(k) for k in "ABC")),
          "simulated hands, random work order:   A {:.2f} s    B {:.2f} s    C {:.2f} s".format(*(mean("random", k) for k in "ABC")),
          "simulated hands, fixed work order:   A {:.2f} s    B {:.2f} s    C {:.2f} s".format(*(mean("fixed", k) for k in "ABC")),
          "Real and simulated reaches differ in length and speed. Known ideas, small own setup, simulated robot.",
          "Hand data: doi.org/10.17605/OSF.IO/J3QC8 (CC BY 4.0). The authors have no part in this project."], max(left / FPS, 5))
    out.close()
    print("seconds", n / FPS)


if __name__ == "__main__":
    main()
