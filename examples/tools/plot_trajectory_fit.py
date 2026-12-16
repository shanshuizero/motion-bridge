"""Plot calibrated limb tracks and the axial change between two SDK readbacks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def plot(new_path, old_path, out, title):
    with np.load(new_path, allow_pickle=False) as data, np.load(old_path, allow_pickle=False) as baseline:
        current = {name.removeprefix("take_000_"): data[name] for name in data.files}
        old = {name.removeprefix("take_000_"): baseline[name] for name in baseline.files}
    clock = current["timestamps"] - current["timestamps"][0]
    board = Image.new("RGB", (1290, 1045), "#101922")
    pen = ImageDraw.Draw(board)
    def font(size):
        try:
            return ImageFont.truetype("segoeui.ttf", size)
        except OSError:
            return ImageFont.load_default()

    def panel(x, y, heading, series, bounds=None):
        left, top, width, height = x + 55, y + 35, 532, 203
        values = np.concatenate([v[np.isfinite(v)] for v, _, _ in series])
        lo, hi = bounds or ((float(values.min()), float(values.max())) if values.size else (-1., 1.))
        padding = max((hi-lo) * .04, .001)
        if not bounds:
            lo, hi = lo-padding, hi+padding
        span = max(float(clock[-1]), 1e-9)
        pen.text((x+6, y), heading, font=font(18), fill="#e4edf3")
        for i in range(5):
            gx, gy = left+width*i/4, top+height*i/4
            pen.line((gx, top, gx, top+height), fill="#2c3b48")
            pen.line((left, gy, left+width, gy), fill="#2c3b48")
            pen.text((left-7, gy), f"{hi-(hi-lo)*i/4:.2f}", anchor="rm", font=font(13), fill="#afbdc8")
            pen.text((gx, top+height+5), f"{span*i/4:.1f}", anchor="mt", font=font(13), fill="#afbdc8")
        for values, color, stroke in series:
            xy = np.column_stack((left + width*clock/span, top + height*(hi-values)/(hi-lo)))
            for pair in zip(xy, xy[1:]):
                if np.isfinite(pair).all():
                    pen.line([tuple(item) for item in pair], fill=color, width=stroke)

    pen.text((34, 24), title, font=font(35), fill="#f3f7fa")
    pen.text((35, 76), "Shoulder-relative positions in meters. Thick muted lines = source fitted to target bone lengths. Thin lines = FBX readback.",
             font=font(17), fill="#b5c9d4")
    pen.text((35, 104), "Position axes: X blue, Y green, Z orange. Roll panels show the old FBX in gray and the corrected FBX in color. Time in seconds.",
             font=font(17), fill="#b5c9d4")
    colors = ("#4ea9ff", "#6cdda0", "#ffab66")
    references = ("#204f78", "#2a694f", "#85512d")
    for col, label in enumerate(("arm_L", "arm_R")):
        x = 34 + 624 * col
        name = "Left" if col == 0 else "Right"
        for row, point in enumerate(("Elbow", "Wrist"), 1):
            expected = current[f"{label}_expected_relative_m"][:, row]
            result = current[f"{label}_target_relative_m"][:, row]
            series = [(expected[:, i], references[i], 6) for i in range(3)]
            series += [(result[:, i], colors[i], 2) for i in range(3)]
            panel(x, 148 + (row-1)*284, f"{name} {point} XYZ", series)
        old_roll = old[f"{label}_target_roll_deg"]
        roll = current[f"{label}_target_roll_deg"]
        panel(x, 716, f"{name} Axial Roll (upper blue, forearm orange)",
              [(old_roll[:, 0], "#78858f", 2), (old_roll[:, 1], "#c7ced3", 2),
               (roll[:, 0], colors[0], 3), (roll[:, 1], colors[2], 3)], (-185., 185.))
    pen.text((35, 1011), "Roll curves omit frames where the shoulder-elbow-wrist plane falls below the 5-degree observation threshold.",
             font=font(15), fill="#b5c9d4")
    board.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrected", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    plot(args.corrected, args.baseline, args.output, args.title)
