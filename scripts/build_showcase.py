"""Reuse the installed high-resolution-showcase frame helper; never upscale UI."""
import argparse
from pathlib import Path
import runpy

from PIL import Image


def build(helper: Path, sources: Path, output: Path):
    frame = runpy.run_path(str(helper))['frame']
    for name in ('sentinel-overview', 'sentinel-performance'):
        source = sources / f'{name}-4k.png'
        with Image.open(source) as image:
            if image.size != (3840, 2160):
                raise ValueError(f'Expected a native 3840x2160 source: {source}')
        preview = output / f'{name}-preview.webp'
        if preview.exists():
            raise ValueError(f'Refusing overwrite: {preview}')
        target = output / f'{name}.png'
        metadata = frame(source, target, (4480, 2520), 'light')
        if metadata['scale'] != 1 or not metadata['interior_pixels_preserved']:
            raise ValueError('Source pixels must remain unchanged in the full mockup')
        with Image.open(target) as image:
            image.thumbnail((1920,1080), Image.Resampling.LANCZOS)
            with preview.open('xb') as stream:
                image.save(stream, format='WEBP', quality=92, method=6)
        print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('helper', type=Path, help='Existing high-resolution-showcase frame.py')
    parser.add_argument('sources', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.helper,args.sources,args.output)
