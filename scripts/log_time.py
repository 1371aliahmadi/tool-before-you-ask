"""Adds one line to TIMES.md. Usage: log_time.py STEP START_EPOCH END_EPOCH GPU_LOG NOTE"""
import sys
from datetime import datetime
from pathlib import Path
step, a, b, log, note = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
mem = [int(l.split()[1]) for l in open(log) if len(l.split()) == 2 and a <= int(l.split()[0]) <= b]
f = Path(__file__).parents[1] / "TIMES.md"
if not f.exists():
    f.write_text("# Times\n\nGPU memory is the highest total of the whole laptop GPU, sampled every 2 s. "
                 "Desktop and browser alone use about 500 to 850 MiB.\n\n| step | start | end | minutes | highest GPU memory | note |\n|---|---|---|---|---|---|\n")
t = lambda e: datetime.fromtimestamp(e).strftime("%Y-%m-%d %H:%M")
with open(f, "a") as h:
    h.write(f"| {step} | {t(a)} | {t(b)} | {(b - a) / 60:.0f} | {max(mem) if mem else 'not sampled'} MiB | {note} |\n")
