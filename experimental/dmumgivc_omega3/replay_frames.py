"""Create a silent GIF directly from computed PPM frames."""
import sys
from pathlib import Path
from PIL import Image
root = Path(sys.argv[1] if len(sys.argv) > 1 else "run")
out = sys.argv[2] if len(sys.argv) > 2 else "replay.gif"
paths = sorted(root.glob("frame_*.ppm"))
if len(paths) != 24:
    raise ValueError("expected 24 generated frames")
frames = []
for path in paths:
    with Image.open(path) as im:
        frames.append(im.convert("RGB"))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=140, loop=0)
