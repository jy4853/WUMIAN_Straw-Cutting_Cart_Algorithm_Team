"""生成原尺寸掩码和小车使用的三区占比。"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from network import StrawNet
from train import ROOT, tensor


@torch.inference_mode()
def predict(net, path, output):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw)
        mask = (net(tensor(image)[None])[0, 0] >= 0).numpy()
        result = Image.fromarray(mask.astype("uint8") * 255).resize(
            image.size, Image.Resampling.NEAREST
        )
    result.save(output / f"{path.stem}_mask.png")
    zones = np.array_split(np.asarray(result) > 0, 3, axis=1)
    with (output / f"{path.stem}_zones.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["zone", "fraction"])
        for name, zone in zip(("left", "middle", "right"), zones):
            writer.writerow([name, zone.mean() if zone.size else ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "results/best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cnn")
    args = parser.parse_args()
    torch.set_num_threads(4)
    net = StrawNet()
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net.eval()
    paths = [args.source]
    if args.source.is_dir():
        paths = sorted(p for p in args.source.iterdir()
                       if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths or len({p.stem.lower() for p in paths}) != len(paths):
        parser.error("请提供图片，并确保文件主名互不重复")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        predict(net, path, args.out)
    print(len(paths), args.out)


if __name__ == "__main__":
    main()
