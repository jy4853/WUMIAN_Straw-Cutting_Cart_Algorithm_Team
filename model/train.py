"""按验证集 IoU 保存权重。测试集只在显式指定时读取。"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from network import StrawNet

ROOT = Path(__file__).resolve().parent
SIZE = (320, 192)


def tensor(image):
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255


class Pairs(Dataset):
    def __init__(self, folder):
        self.files = sorted((folder / "images").glob("*.png"))
        if not self.files:
            raise ValueError(f"没有 PNG 图片：{folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as im, Image.open(path.parents[1] / "masks" / path.name) as mask:
            if im.size != mask.size:
                raise ValueError(f"标注尺寸不匹配：{path}")
            y = mask.convert("L").resize(SIZE, Image.Resampling.NEAREST)
            return tensor(im), torch.from_numpy(np.array(y) > 0)[None].float()


@torch.inference_mode()
def evaluate(net, loader):
    net.eval()
    tp = pred = truth = 0
    for x, y in loader:
        mask = net(x) >= 0
        tp += (mask & y.bool()).sum().item()
        pred += mask.sum().item()
        truth += y.sum().item()
    return tp / max(pred, 1), tp / max(truth, 1), tp / max(pred + truth - tp, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights", type=Path, default=ROOT / "results/best.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    net = StrawNet()
    if args.test:
        net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        print("test P/R/IoU", evaluate(net, DataLoader(Pairs(args.data / "test"), 8)))
        return
    train = DataLoader(Pairs(args.data / "train"), 8, shuffle=True)
    val = DataLoader(Pairs(args.data / "val"), 8)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        net.train()
        for x, y in train:
            optimizer.zero_grad()
            logits = net(x)
            prob = logits.sigmoid()
            dice = (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, y) + 1 - dice
            loss.backward()
            optimizer.step()
        scores = evaluate(net, val)
        print(epoch, "val P/R/IoU", scores, flush=True)
        if scores[2] > best:
            best = scores[2]
            torch.save(net.state_dict(), args.weights)


if __name__ == "__main__":
    main()
