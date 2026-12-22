"""实拍稀疏标注实验。未标记像素不参加损失和指标计算。"""
import argparse
import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from network import StrawNet

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "results/field"
SIDE = 300
DIGESTS = {
    "train": "6ce463f53b52b445093c90f53a2a9c09faea9b62b475c7674f9a4b58d00f948f",
    "val": "0022f4b33ac2159708949c12c38902a52420fe37e0298213b7b21b4fed427509",
    "test": "eaae4103eaaf705f0a6012afc91d41746136bddf0085a885f8744d1f478c4a81",
}


def split(i):
    if i >= 40:
        return "test"
    return "val" if 16 <= i <= 22 else "train"


def labels():
    rows = (ROOT / "field_strokes.txt").read_text().splitlines()
    if [int(row.split()[0]) for row in rows] != list(range(1, 51)):
        raise ValueError("标注编号应连续且唯一")
    for row in rows:
        idx, data = row.split(maxsplit=1)
        fg, bg = data.split("|")
        masks = []
        for section, width in [(fg, 3), (bg, 5)]:
            plane = Image.new("L", (SIDE, SIDE))
            for segment in section.split():
                xy = tuple(map(int, segment.split(",")))
                if len(xy) != 4 or not all(0 <= v < SIDE for v in xy):
                    raise ValueError(row)
                ImageDraw.Draw(plane).line(xy, fill=255, width=width)
            masks.append(np.asarray(plane) > 0)
        a, b = masks
        if not a.any() or not b.any() or (a & b).any():
            raise ValueError(f"标注缺失或冲突：{idx}")
        yield int(idx), np.where(a, 255, np.where(b, 0, 128)).astype("uint8")


def samples(folder, part):
    result = []
    digest = hashlib.sha256()
    for i, mask in labels():
        if part != split(i):
            continue
        path = folder / f"秸秆图片{i}.jpg"
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        with Image.open(path) as im:
            if im.size != (1024, 1024):
                raise ValueError(f"图片尺寸不匹配：{i}")
            rgb = np.array(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        result.append((i, x, torch.from_numpy(mask)))
    if digest.hexdigest() != DIGESTS[part]:
        raise ValueError(f"{part} 图片与标注版本不匹配，请使用原始压缩包的文件和编号")
    return result


def crop(sample):
    _, x, y = sample
    coords = torch.nonzero(y != 128)
    r, c = coords[random.randrange(len(coords))].tolist()
    r, c = [min(SIDE - 96, max(0, v - random.randrange(15, 81))) for v in (r, c)]
    x, y = x[:, r:r+96, c:c+96], y[r:r+96, c:c+96]
    turns = random.randrange(4)
    x, y = (t.rot90(turns, (-2, -1)) for t in (x, y))
    if random.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    return (x * random.uniform(0.85, 1.15)).clamp(0, 1), y


@torch.inference_mode()
def scores(net, data):
    net.eval()
    for i, x, y in data:
        p = net(x[None])[0, 0].sigmoid()
        keep = y != 128
        yield i, p[keep].numpy(), (y[keep] == 255).numpy()


def counts(p, y, threshold):
    hit = p >= threshold
    return np.array([(hit & y).sum(), (hit & ~y).sum(),
                     (~hit & y).sum(), (~hit & ~y).sum()])


def metrics(total):
    tp, fp, fn, tn = total
    recall = tp / max(tp + fn, 1)
    return dict(precision=tp / max(tp + fp, 1), recall=recall,
                iou=tp / max(tp + fp + fn, 1),
                balanced_accuracy=(recall + tn / max(tn + fp, 1)) / 2)


def train(folder, out):
    random.seed(42)
    torch.manual_seed(42)
    train_data, val = samples(folder, "train"), samples(folder, "val")
    net = StrawNet()
    net.load_state_dict(torch.load(ROOT / "synthetic.pt", map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008)
    best = -1
    for epoch in range(1, 21):
        net.train()
        pool = train_data * 3
        random.shuffle(pool)
        for start in range(0, len(pool), 8):
            xx, yy = zip(*(crop(item) for item in pool[start:start+8]))
            y = torch.stack(yy)
            logits = net(torch.stack(xx))[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, (y == 255).float(), reduction="none")
            value = sum(loss[y == k].mean() for k in (0, 255) if (y == k).any())
            opt.zero_grad()
            value.backward()
            opt.step()
        predictions = list(scores(net, val))
        for t in range(20, 81, 5):
            cm = sum(counts(p, y, t / 100) for _, p, y in predictions)
            result = metrics(cm)
            if result["balanced_accuracy"] > best:
                best = result["balanced_accuracy"]
                torch.save(dict(state=net.state_dict(), threshold=t / 100, epoch=epoch),
                           out / "field.pt")
                print(epoch, t / 100, {k: round(float(v), 5) for k, v in result.items()}, flush=True)


def test(folder, out, weights):
    data = samples(folder, "test")
    with (out / "test.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "image", "TP", "FP", "FN", "TN", "precision",
                         "recall", "iou", "balanced_accuracy"])
        for name, path in [("synthetic", ROOT / "synthetic.pt"), ("field", weights)]:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            net = StrawNet()
            net.load_state_dict(obj.get("state", obj))
            total = np.zeros(4, dtype=int)
            for i, p, y in scores(net, data):
                cm = counts(p, y, obj.get("threshold", 0.5))
                total += cm
                writer.writerow([name, i, *cm, *metrics(cm).values()])
            writer.writerow([name, "all", *total, *metrics(total).values()])
            print(name, total, {k: round(float(v), 5) for k, v in metrics(total).items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "test", "masks"])
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    if args.action == "masks":
        for index, label in labels():
            path = args.out / split(index)
            path.mkdir(exist_ok=True)
            Image.fromarray(label).save(path / f"{index:02d}.png")
    elif not args.images:
        parser.error("训练和测试需要 --images")
    elif args.action == "train":
        train(args.images, args.out)
    else:
        test(args.images, args.out, args.weights or args.out / "field.pt")
