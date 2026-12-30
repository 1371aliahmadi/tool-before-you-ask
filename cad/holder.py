"""Tool holder for the 4 tools, drawn in CadQuery. Units: mm. Run: python cad/holder.py"""
import json
from pathlib import Path

import cadquery as cq
import trimesh

HERE = Path(__file__).parent
DEPTH, LENGTH, HEIGHT = 80, 560, 80         # x, y, z: the same outer box as in toolhelper/scene.py
SLOT_Y = (-240, -80, 80, 240)               # middle of each slot
SLOT = (23, 15)                             # one size for all tools: the wrench bar (20 x 8) and the brush neck (12 x 12) fit
FLOOR = 15                                  # slot bottom; the tools end at 20 mm
CLEAR = 1.5                                 # smallest gap wanted between tool and slot

# part of each tool that stands inside the holder: name -> (kind, size), from toolhelper/scene.py
TOOLS = {"screwdriver": ("round", 8), "wrench": ("bar", (20, 8)), "hex_key": ("round", 12), "brush": ("bar", (12, 12))}


def holder():
    body = cq.Workplane("XY").box(DEPTH, LENGTH, HEIGHT, centered=(True, True, False))
    body = body.edges("|Z").fillet(6)
    # room under the block between the slots: less material, stands on four feet areas
    for y in (-160, 0, 160):
        body = body.cut(cq.Workplane("XY").center(0, y).rect(DEPTH + 2, 90).extrude(HEIGHT - 20))
    spots = [(0, y) for y in SLOT_Y]
    body = body.cut(cq.Workplane("XY").workplane(offset=FLOOR).pushPoints(spots).rect(*SLOT).extrude(HEIGHT))
    # sloped rim that guides a tool back into the slot
    for x, y in spots:
        body = body.cut(cq.Workplane("XY").workplane(offset=HEIGHT - 5).center(x, y).rect(*SLOT)
                        .workplane(offset=5).rect(SLOT[0] + 10, SLOT[1] + 10).loft(combine=True))
    # screw holes (5.5 mm for M5) next to the slots, from the top down to the table
    holes = [(x, y) for y in SLOT_Y for x in (-29, 29)]
    return body.cut(cq.Workplane("XY").pushPoints(holes).circle(2.75).extrude(HEIGHT))


def tool_inside(kind, size, y):
    w = cq.Workplane("XY").workplane(offset=20).center(0, y)
    return (w.circle(size / 2) if kind == "round" else w.rect(*size)).extrude(HEIGHT - 20)


def check(body):
    """Every tool in every slot: no overlap and enough room."""
    out = {}
    for name, (kind, size) in TOOLS.items():
        for y in SLOT_Y:
            t = tool_inside(kind, size, y)
            assert body.intersect(t).solids().size() == 0, (name, y)
            gap = body.val().distance(t.val())
            assert gap >= CLEAR - 1e-6, (name, y, gap)
        out[name] = round(gap, 2)
    return out


if __name__ == "__main__":
    b = holder()
    assert b.val().isValid() and b.solids().size() == 1
    gaps = check(b)
    cq.exporters.export(b, str(HERE / "holder.step"))
    cq.exporters.export(b, str(HERE / "holder.stl"), tolerance=0.05, angularTolerance=0.2)
    size = trimesh.load(HERE / "holder.stl").extents      # measured on the exported file
    info = {"size_mm": [round(float(v), 2) for v in size], "volume_cm3": round(b.val().Volume() / 1000, 1),
            "smallest_gap_mm": gaps}
    json.dump(info, open(HERE / "holder.json", "w"), indent=1)
    print(info)
