"""Rank test samples by BiMSeg foreground mIoU minus the strongest baseline."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def read_mask(path, classes, binary_255=False, ignore=None):
    with Image.open(path) as image:
        mask = np.asarray(image).copy()
    if mask.ndim != 2:
        raise ValueError(f'Expected an indexed mask: {path}')
    if binary_255:
        if not np.isin(mask, [0, 255]).all():
            raise ValueError(f'Expected a 0/255 BiMSeg mask: {path}')
        return (mask == 255).astype(np.uint8)
    valid = (mask >= 0) & (mask < classes)
    if ignore is not None:
        valid |= mask == ignore
    if not valid.all():
        raise ValueError(f'Unexpected class IDs: {path}')
    return mask


def score(gt, pred, classes, ignore):
    if gt.shape != pred.shape:
        raise ValueError('GT and prediction dimensions differ')
    valid = gt != ignore
    gt, pred = gt[valid], pred[valid]
    ious = []
    for k in range(1, classes):
        target, found = gt == k, pred == k
        union = np.count_nonzero(target | found)
        if union:
            ious.append(np.count_nonzero(target & found) / union)
    return float(np.mean(ious)) if ious else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--bimseg', type=Path, required=True, help='BiMSeg masks directory')
    p.add_argument('--baselines', nargs='+', required=True, metavar='NAME=MASK_DIR')
    p.add_argument('--classes', type=int, required=True, help='Total classes including background')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--bimseg-suffix', default='_mask')
    p.add_argument('--bimseg-binary-255', action='store_true')
    a = p.parse_args()
    if a.classes < 2 or a.top < 1 or (a.bimseg_binary_255 and a.classes != 2):
        p.error('Invalid class count, top count or binary encoding')
    models = {}
    for entry in a.baselines:
        name, sep, path = entry.partition('=')
        if not sep or not name or not path or name in models:
            p.error('Supply unique NAME=MASK_DIR entries')
        models[name] = Path(path)
    keys = list(dict.fromkeys(x.strip() for x in a.split.read_text(encoding='utf-8-sig').splitlines() if x.strip()))
    rows = []
    for key in keys:
        if Path(key).is_absolute() or '..' in Path(key).parts:
            raise ValueError(f'Invalid sample ID: {key}')
        gt = read_mask(a.gt / (key + '.png'), a.classes, ignore=255)
        if not ((gt > 0) & (gt < a.classes)).any():
            continue
        pred = read_mask(a.bimseg / (key + a.bimseg_suffix + '.png'), a.classes, a.bimseg_binary_255)
        ours = score(gt, pred, a.classes, 255)
        baseline_scores = {name: score(gt, read_mask(root / (key + '.png'), a.classes), a.classes, 255)
                           for name, root in models.items()}
        best = max(baseline_scores, key=baseline_scores.get)
        delta = ours - baseline_scores[best]
        rows.append(dict(sample=key, bimseg=ours, best_baseline=best, delta=delta,
                         **{'iou_' + name: value for name, value in baseline_scores.items()}))
    if not rows:
        raise ValueError('No samples with annotated foreground')
    rows.sort(key=lambda row: (-row['delta'], -row['bimseg'], row['sample']))
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / 'ranking.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chosen = [row['sample'] for row in rows if row['delta'] > 0][:a.top]
    (a.output / 'selected.txt').write_text(''.join(key + '\n' for key in chosen), encoding='utf-8')
    print(f'Ranked {len(rows)} samples; selected {len(chosen)} positive-gap examples')


if __name__ == '__main__':
    main()
