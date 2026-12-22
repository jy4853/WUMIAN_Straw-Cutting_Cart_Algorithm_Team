"""为逐图复核导出标注和候选掩码，不回写训练数据。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from field import labels, split, DEFAULT


def export(images, predictions, out):
    for i, mask in labels():
        dest = out / split(i)
        for name in ("稀疏标注", "整图草稿", "标注预览"):
            (dest / name).mkdir(parents=True, exist_ok=True)
        stem = f"秸秆图片{i}"
        with Image.open(images / f"{stem}.jpg") as photo:
            rgb = np.array(photo.convert("RGB"))
            strokes = np.array(Image.fromarray(mask).resize(photo.size, Image.Resampling.NEAREST))
        with Image.open(predictions / f"{stem}_mask.png") as pred:
            draft = np.array(pred)
        if draft.shape != strokes.shape or not np.isin(draft, [0, 255]).all():
            raise ValueError(f"预测掩码格式不符：{stem}")
        draft[strokes != 128] = strokes[strokes != 128]
        rgb[strokes == 255] = [0, 255, 90]
        rgb[strokes == 0] = [255, 45, 60]
        Image.fromarray(strokes).save(dest / "稀疏标注" / f"{stem}.png")
        Image.fromarray(draft).save(dest / "整图草稿" / f"{stem}.png")
        Image.fromarray(rgb).save(dest / "标注预览" / f"{stem}.jpg", quality=88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("--predictions", type=Path, default=DEFAULT / "predictions")
    parser.add_argument("--out", type=Path, default=DEFAULT / "review")
    args = parser.parse_args()
    export(args.images, args.predictions, args.out)
