"""Compress a directory of images using the 180-image experiment's JPEG policy."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

from PIL import Image, __version__ as pillow_version


def jpeg_bytes(image, quality):
    output = io.BytesIO()
    image.save(output, format='JPEG', quality=quality, progressive=True, optimize=True, subsampling=2)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-bytes', type=int, default=500000)
    parser.add_argument('--max-quality', type=int, default=95)
    parser.add_argument('--suffix', default='', help='optional suffix added to the output stem')
    args = parser.parse_args()
    if not 1 <= args.max_quality <= 95 or args.max_bytes <= 0:
        parser.error('max-quality must be between 1 and 95; max-bytes must be positive')
    source, target = args.input_dir.resolve(), args.output_dir.resolve()
    if source == target:
        parser.error('input and output directories must differ')
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'})
    if not files:
        parser.error('no supported image files found')
    names = [p.stem + args.suffix + '.jpg' for p in files]
    if len(names) != len(set(names)):
        parser.error('multiple input files would map to the same output filename')
    target.mkdir(parents=True, exist_ok=True)
    if any((target / name).exists() for name in names) or (target / 'manifest.csv').exists():
        parser.error('an output file already exists; use an empty output directory')
    rows = []
    for path, name in zip(files, names):
        with Image.open(path) as original:
            image = original.convert('RGB')
        lo, hi = 1, args.max_quality
        if len(jpeg_bytes(image, lo)) > args.max_bytes:
            raise ValueError(f'{path.name} exceeds the size limit even at quality 1')
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(jpeg_bytes(image, mid)) <= args.max_bytes:
                lo = mid
            else:
                hi = mid - 1
        data = jpeg_bytes(image, lo)
        (target / name).write_bytes(data)
        rows.append([path.name, name, image.width, image.height, lo, len(data), hashlib.sha256(data).hexdigest(), pillow_version])
        if len(rows) % 20 == 0:
            print(f'{len(rows)}/{len(files)}', flush=True)
    with (target / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source', 'output', 'width', 'height', 'quality', 'bytes', 'sha256', 'pillow_version'])
        writer.writerows(rows)
    print(f'Wrote {len(rows)} images and manifest.csv to {target}')


if __name__ == '__main__':
    main()
