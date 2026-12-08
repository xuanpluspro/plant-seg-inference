"""Batch segmentation: CUDA full images or explicit probability-blended tiles."""
import argparse
import csv
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from inference.images import plan_images, overlay_image, save_image
from inference.records import sha256_file, open_run, atomic_json
from inference.postprocess import keep_largest_component


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--input', '--data-path', dest='source', type=Path, required=True)
    p.add_argument('--output', type=Path, help='Default: sibling <input stem>visual')
    p.add_argument('--mode', choices=['full', 'tile'], default='full')
    p.add_argument('--device', default='cuda:0', help='CUDA device only; no automatic CPU fallback')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--tile-size', type=int, default=512)
    p.add_argument('--overlap', type=int, default=128)
    p.add_argument('--alpha', type=float, default=.4)
    p.add_argument('--jpg-quality', type=int, default=90)
    p.add_argument('--threshold', type=float, help='Optional binary foreground probability threshold; default argmax')
    p.add_argument('--save-mask', action='store_true', help='Optional PNG mask; binary IDs encoded 0/255')
    p.add_argument('--save-probabilities', action='store_true', help='Optional float32 CxHxW NPY; may be large')
    p.add_argument('--largest-component', action=argparse.BooleanOptionalAction, default=True,
                   help='Keep only the largest non-background connected region (default: enabled)')
    p.add_argument('--connectivity', type=int, choices=[4, 8], default=8)
    p.add_argument('--color-model', type=Path, help='Optional trusted 14D XGBoost/SVM/RandomForest pickle')
    p.add_argument('--trust-color-model', action='store_true')
    p.add_argument('--color-green-label', type=int, default=1)
    p.add_argument('--color-senescent-label', type=int, default=0)
    p.add_argument('--color-threshold', type=float, default=.5)
    p.add_argument('--color-chunk-size', type=int, default=65536)
    p.add_argument('--save-color-mask', action='store_true', help='Save indexed three-class PNG')
    writes = p.add_mutually_exclusive_group()
    writes.add_argument('--resume', action='store_true', help='Skip completed, unchanged inputs after checking run settings')
    writes.add_argument('--overwrite', action='store_true', help='Reprocess all inputs and replace matching outputs in the existing output directory')
    p.add_argument('--metrics-only', action='store_true')
    p.add_argument('--gt', type=Path, help='Indexed GT PNG directory')
    p.add_argument('--split', type=Path, help='List of relative image stems')
    return p


def main(args):
    if not 0 <= args.alpha <= 1 or not 1 <= args.jpg_quality <= 100:
        raise ValueError('Require alpha in [0,1] and JPG quality in [1,100]')
    if args.tile_size < 64 or args.tile_size % 32 or not 0 <= args.overlap < args.tile_size:
        raise ValueError('Require tile-size >=64 divisible by 32, and 0 <= overlap < tile-size')
    if args.threshold is not None and not 0 < args.threshold < 1:
        raise ValueError('Threshold must be in (0,1)')
    if args.color_chunk_size < 1 or not 0 < args.color_threshold < 1:
        raise ValueError('Invalid color chunk size or threshold')
    if args.save_color_mask and not args.color_model:
        raise ValueError('--save-color-mask requires --color-model')
    if args.metrics_only and (not args.gt or not args.split or args.color_model or
                              args.save_mask or args.save_probabilities or args.largest_component):
        raise ValueError('Metrics-only requires --gt --split --no-largest-component and no image export options')
    color_classifier = None
    if args.color_model:
        from inference.color_classification import (ColorClassifier, classify_foreground,
            color_mask, color_overlay, export_color_csv)
        color_classifier = ColorClassifier(args.color_model, args.trust_color_model,
            args.color_green_label, args.color_senescent_label, args.color_threshold)
    if args.largest_component:
        from scipy import ndimage  # Fail early if the postprocessing dependency is missing.
    import torch
    from inference.checkpoints import load_model
    from inference.engine import predict_image
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required. This tool does not fall back to CPU.')
    torch.cuda.set_device(device)
    args.source = args.source.resolve()
    output = (args.output or args.source.with_name(args.source.stem+'visual')).resolve()
    plan = plan_images(args.source, output)
    if args.split:
        ids = list(dict.fromkeys(line.strip() for line in args.split.read_text(encoding='utf-8-sig').splitlines() if line.strip()))
        by_id = {relative.with_suffix('').as_posix(): (path, relative, target) for path, relative, target in plan}
        if len(by_id) != len(plan) or not ids or any(key not in by_id for key in ids):
            raise ValueError('Empty split, unknown sample ID or duplicate image stem')
        plan = [by_id[key] for key in ids]
    config = dict(weights_sha256=sha256_file(args.weights), source=str(args.source),
                  mode=args.mode, amp=args.amp, tile_size=args.tile_size, overlap=args.overlap,
                  alpha=args.alpha, jpg_quality=args.jpg_quality, threshold=args.threshold,
                  save_mask=args.save_mask, save_probabilities=args.save_probabilities,
                  largest_component=args.largest_component, connectivity=args.connectivity,
                  upstream=json.loads((Path(__file__).parent/'UPSTREAM.json').read_text())['commit'])
    if args.split:
        config['split_sha256'] = sha256_file(args.split)
    if args.metrics_only:
        gt_root = args.gt.resolve()
        if output == gt_root or gt_root in output.parents:
            raise ValueError('Output must be outside GT directory')
        config['metrics_only_gt'] = str(gt_root)
    if color_classifier is None:
        config['overlay_palette'] = 'red-foreground-v1'
    if color_classifier is not None:
        config['color'] = dict(schema='xgboostcolor-14d-v1',
            model_sha256=sha256_file(args.color_model), green_label=args.color_green_label,
            senescent_label=args.color_senescent_label, threshold=args.color_threshold,
            chunk_size=args.color_chunk_size, save_mask=args.save_color_mask)
    state, manifest = open_run(output, config, args.resume, overwrite=args.overwrite)
    logger = logging.getLogger('inference')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output/'meta/console.log', mode='w' if args.overwrite else 'a', encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
        logger.addHandler(handler)
    try:
        model, model_config = load_model(args.weights, device)
        classes = model_config['num_classes']
        if color_classifier is not None and classes != 2:
            raise ValueError('Color stage requires a binary vegetation/background segmentation model')
        if args.threshold is not None and classes != 2:
            raise ValueError('--threshold is supported only for binary checkpoints')
        logger.info('GPU=%s | images=%d | mode=%s | AMP=%s | output=%s',
                    torch.cuda.get_device_name(device), len(plan), args.mode, args.amp, output)
        for index, (path, relative, target) in enumerate(plan, 1):
            key = relative.as_posix()
            stat = path.stat()
            signature = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            sample = relative.with_suffix('').as_posix()
            if args.metrics_only:
                gt_path = gt_root / (sample + '.png')
                signature['gt_sha256'] = sha256_file(gt_path)
            previous = state['completed'].get(key)
            extra = output/'extras'/relative.parent
            mask_path = (output/'masks'/relative.parent)/(relative.stem+'_mask.png')
            prob_path = extra/(relative.stem+'_prob.npy')
            color_path = (output/'color_masks'/relative.parent)/(relative.stem+'_color_mask.png')
            required = [target] + ([mask_path] if args.save_mask else []) + ([prob_path] if args.save_probabilities else [])
            if args.metrics_only:
                required = []
            if color_classifier is not None and args.save_color_mask:
                required.append(color_path)
            if previous and previous['input'] == signature and all(p.is_file() for p in required):
                logger.info('[%d/%d] skip completed %s', index, len(plan), key)
                continue
            if not previous and not args.resume and not args.overwrite and any(p.exists() for p in required):
                raise FileExistsError(f'Untracked output exists: {target}; use a fresh output directory')
            with Image.open(path) as source:
                image = source.convert('RGB')
            logger.info('[%d/%d] %s | %dx%d', index, len(plan), key, image.width, image.height)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            try:
                labels, probabilities = predict_image(model, image, device, args.amp, args.mode,
                    args.tile_size, args.overlap, classes, args.threshold, args.save_probabilities)
            except torch.OutOfMemoryError:
                logger.error('CUDA OOM for %s. No resizing, tiling or CPU fallback was performed. '
                             'For tiles, rerun with --mode tile and a NEW --output.', key)
                raise
            torch.cuda.synchronize(device)
            seconds = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated(device)/1024**3
            if args.metrics_only:
                with Image.open(gt_path) as target_image:
                    gt = np.asarray(target_image).copy()
                if gt.shape != labels.shape or not (((gt >= 0) & (gt < classes)) | (gt == 255)).all():
                    raise ValueError(f'Expected same-size indexed GT with valid classes: {gt_path}')
                valid = gt != 255
                ious = []
                for k in range(1, classes):
                    actual, predicted = (gt == k) & valid, (labels == k) & valid
                    union = np.count_nonzero(actual | predicted)
                    if union:
                        ious.append(np.count_nonzero(actual & predicted) / union)
                state['completed'][key] = dict(input=signature, sample=sample,
                    foreground_pixels=int(np.count_nonzero((gt > 0) & valid)),
                    miou_foreground=float(np.mean(ious)) if ious else None)
                atomic_json(state, manifest)
                continue
            post_start = time.perf_counter()
            if args.largest_component:
                labels, component_stats = keep_largest_component(labels, args.connectivity)
                logger.info('components=%d | foreground=%d -> %d pixels | removed=%d',
                            component_stats['components'], component_stats['foreground_before'],
                            component_stats['foreground_after'], component_stats['removed_pixels'])
            else:
                component_stats = {}
            postprocess_seconds = time.perf_counter()-post_start
            color_stats = None
            display_labels = labels
            if color_classifier is not None:
                color_start = time.perf_counter()
                display_labels, color_stats = classify_foreground(
                    np.asarray(image), labels > 0, color_classifier, args.color_chunk_size)
                color_stats['color_seconds'] = time.perf_counter()-color_start
                logger.info('green=%d | senescent=%d | senescent_ratio=%s',
                    color_stats['green_pixels'], color_stats['senescent_pixels'],
                    color_stats['senescent_ratio'])
            save_start = time.perf_counter()
            if color_classifier is not None and args.save_color_mask:
                save_image(color_mask(display_labels), color_path)
            if args.save_mask:
                save_image(Image.fromarray(labels*255 if classes == 2 else labels), mask_path)
            if args.save_probabilities:
                extra.mkdir(parents=True, exist_ok=True)
                temporary = prob_path.with_suffix('.npy.tmp')
                with temporary.open('wb') as stream:
                    np.save(stream, probabilities, allow_pickle=False)
                temporary.replace(prob_path)
            # Overlay saved last; record is written only after all requested files succeed.
            visual = (color_overlay(image, display_labels, args.alpha) if color_classifier is not None
                      else overlay_image(image, labels, args.alpha))
            save_image(visual, target, args.jpg_quality)
            state['completed'][key] = dict(input=signature, width=image.width, height=image.height,
                inference_seconds=seconds, postprocess_seconds=postprocess_seconds,
                component_stats=component_stats, save_seconds=time.perf_counter()-save_start,
                peak_allocated_gib=peak, overlay=str(target.relative_to(output)))
            if color_stats is not None:
                state['completed'][key]['color_stats'] = color_stats
            atomic_json(state, manifest)
            if color_classifier is not None:
                export_color_csv(output, state['completed'])
            logger.info('inference=%.2fs | peak=%.2f GiB | saved=%s', seconds, peak, target.name)
        with (output/'meta/per_image.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            if args.metrics_only:
                writer = csv.DictWriter(stream, fieldnames=['sample','foreground_pixels','miou_foreground'], extrasaction='ignore')
                writer.writeheader()
                writer.writerows(state['completed'].values())
                return
            fields = ['image','width','height','inference_seconds','postprocess_seconds','save_seconds','peak_allocated_gib','overlay']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for key, row in state['completed'].items():
                writer.writerow(dict(image=key, **{k: row[k] for k in fields if k != 'image'}))
        if color_classifier is not None:
            export_color_csv(output, state['completed'])
        logger.info('Finished. Results: %s', output)
    except Exception:
        logger.exception('Inference stopped; completed outputs are retained. Use --resume with the same settings.')
        raise


if __name__ == '__main__':
    main(parser().parse_args())
