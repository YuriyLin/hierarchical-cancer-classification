"""Load a trained checkpoint and predict image files, without refitting or downloading weights."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps

from multicancer.train import Images, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/formal_B/best.pt'))
    parser.add_argument('--images', type=Path, default=Path('slides/assets'))
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path('reports/demo_predictions.csv'))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    if args.out.exists():
        parser.error('Output exists. Choose a different --out to preserve previous results.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable. Use --device cpu or run outside a restricted sandbox.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu.')
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    files = [args.images] if args.images.is_file() else sorted(
        p for p in args.images.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    files = files[:args.limit]
    if not files:
        parser.error('No images found')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    classes = checkpoint['classes']
    if len(classes) != 26:
        raise ValueError('Expected 26 labels')
    model = build_model('B', pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(args.device).eval()
    transform = Images('.', []).transform
    rows = []
    with torch.inference_mode():
        for path in files:
            with Image.open(path) as image:
                x = transform(ImageOps.exif_transpose(image).convert('RGB')).unsqueeze(0)
            probability = model(x.to(args.device)).softmax(1)
            confidence, target = probability.max(1)
            label = classes[target.item()]
            rows.append([str(path), label, confidence.item()])
            print(f'{path.name}: {label.split("/")[-1]} ({confidence.item():.4f})')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'predicted_dataset_label', 'uncalibrated_softmax_score'])
        writer.writerows(rows)
    print(f'Saved {args.out}. Demonstration predictions only, not a new held-out evaluation.')


if __name__ == '__main__':
    main()
