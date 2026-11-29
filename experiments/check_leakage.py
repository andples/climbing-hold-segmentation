"""Find photos shared across train/valid/test in a Roboflow YOLO export, and optionally re-split by photo.

Two images are treated as the same photo if either
  * they share the Roboflow source name (the part before ".rf.<hash>"), or
  * their 16x16 difference hashes differ in <= --hamming bits (catches re-uploads / augmented copies).

    python experiments/check_leakage.py data/detection
    python experiments/check_leakage.py data/detection --resplit data/detection_grouped
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "valid", "test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash(path, size=16):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (img[:, 1:] > img[:, :-1]).flatten()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def load(root):
    items = []  # (split, image_path)
    for split in SPLITS:
        d = root / split / "images"
        if d.exists():
            items += [(split, p) for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]
    return items


def group(items, hamming):
    uf = UnionFind(len(items))
    by_source = defaultdict(list)
    for i, (_, p) in enumerate(items):
        by_source[p.name.split(".rf.")[0]].append(i)
    for idx in by_source.values():
        for j in idx[1:]:
            uf.union(idx[0], j)

    if hamming >= 0:
        hashes = np.stack([dhash(p) for _, p in items]).astype(np.uint8)
        for i in range(len(items)):
            dist = (hashes[i + 1:] != hashes[i]).sum(1)
            for j in np.nonzero(dist <= hamming)[0]:
                uf.union(i, i + 1 + j)

    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def report(items, groups):
    print(f"{len(items)} images, {len(groups)} distinct photos")
    print("images per split:", dict(Counter(s for s, _ in items)))
    leaks = Counter()
    examples = defaultdict(list)
    for g in groups:
        splits = sorted({items[i][0] for i in g})
        if len(splits) > 1:
            key = "+".join(splits)
            leaks[key] += 1
            if len(examples[key]) < 3:
                examples[key].append([items[i][1].name for i in g][:4])
    if not leaks:
        print("No photo appears in more than one split.")
    for key, n in leaks.most_common():
        print(f"  {n:4d} photos shared across {key}")
        for ex in examples[key]:
            print("       e.g.", ex)
    test_imgs = [i for g in groups for i in g if items[i][0] == "test"]
    leaked_test = {i for g in groups if len({items[j][0] for j in g}) > 1 for i in g if items[i][0] == "test"}
    if test_imgs:
        print(f"{len(leaked_test)}/{len(test_imgs)} test images ({100 * len(leaked_test) / len(test_imgs):.1f}%) "
              "have a copy in train or valid.")


def resplit(root, out, items, groups, seed):
    counts = Counter(s for s, _ in items)
    ratios = {s: counts[s] / len(items) for s in SPLITS}
    random.Random(seed).shuffle(groups)
    target = {s: ratios[s] * len(items) for s in SPLITS}
    assigned = Counter()
    for g in sorted(groups, key=len, reverse=True):  # place big groups first, then fill
        split = max(SPLITS, key=lambda s: target[s] - assigned[s])
        assigned[split] += len(g)
        for i in g:
            src_split, img = items[i]
            lbl = root / src_split / "labels" / (img.stem + ".txt")
            for sub, f in (("images", img), ("labels", lbl)):
                if f.exists():
                    dst = out / split / sub / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
    cfg = yaml.safe_load((root / "data.yaml").read_text())
    cfg.update(path=str(out.resolve()), train="train/images", val="valid/images", test="test/images")
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote grouped split to {out}: {dict(assigned)} (seed {seed})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--hamming", type=int, default=10, help="dHash bit threshold (of 256); -1 disables")
    p.add_argument("--resplit", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    items = load(a.root)
    groups = group(items, a.hamming)
    report(items, groups)
    if a.resplit:
        resplit(a.root, a.resplit, items, groups, a.seed)
