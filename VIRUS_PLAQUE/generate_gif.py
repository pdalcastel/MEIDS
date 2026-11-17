"""Create an animated GIF from a directory of PNG frames.

Example:
    python generate_gif.py
    python generate_gif.py --fps 20 --output animation.gif
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image


def natural_sort_key(path: Path) -> tuple[object, ...]:
    """Sort names numerically, so frame_2 comes before frame_10."""
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    )


def make_gif(input_dir: Path, output_path: Path, fps: float, loop: int) -> None:
    frame_paths = sorted(input_dir.glob("*.png"), key=natural_sort_key)
    if not frame_paths:
        raise FileNotFoundError(f"No PNG files found in {input_dir}")
    if fps <= 0:
        raise ValueError("FPS must be greater than zero")

    frames = []
    try:
        for frame_path in frame_paths:
            # Convert to RGB because Pillow's MEDIANCUT quantizer does not
            # support RGBA input, then explicitly limit each frame to GIF's
            # maximum 256-color palette using error-diffusion dithering.
            with Image.open(frame_path) as image:
                frames.append(
                    image.convert("RGB").quantize(
                        colors=256,
                        method=Image.Quantize.MEDIANCUT,
                        dither=Image.Dither.FLOYDSTEINBERG,
                    )
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 / fps),
            loop=loop,
            disposal=2,
        )
    finally:
        for frame in frames:
            frame.close()

    print(f"Created {output_path} from {len(frame_paths)} frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).parent / "large_domain",
        help="Directory containing PNG frames",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "large_domain.gif",
        help="Output GIF path",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10,
        help="Frames per second (default: 10)",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=0,
        help="Number of extra loops; 0 means repeat forever (default: 0)",
    )
    args = parser.parse_args()
    make_gif(args.input_dir, args.output, args.fps, args.loop)


if __name__ == "__main__":
    main()
