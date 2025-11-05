#!/usr/bin/env python3
import argparse
import os
import glob
import imageio.v2 as imageio

def main():
    ap = argparse.ArgumentParser(description="Stitch per-epoch PNGs into an animated GIF.")
    ap.add_argument("--in-dir", default="plots", help="Input directory containing PNG frames")
    ap.add_argument("--pattern", default="epoch_*.png", help="Glob pattern for frames (sorted)")
    ap.add_argument("--out", default=os.path.join("plots", "training.gif"), help="Output GIF path")
    ap.add_argument("--fps", type=float, default=2.0, help="Frames per second")
    args = ap.parse_args()

    frame_paths = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    if not frame_paths:
        raise SystemExit(f"No frames found matching {os.path.join(args.in_dir, args.pattern)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    images = [imageio.imread(p) for p in frame_paths]
    duration = 1.0 / max(1e-6, args.fps)
    imageio.mimsave(args.out, images, duration=duration, loop=0)
    print(f"Wrote GIF: {args.out} ({len(images)} frames)")

if __name__ == "__main__":
    main()
