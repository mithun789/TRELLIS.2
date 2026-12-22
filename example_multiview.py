"""
Image to 3D from several reference images of the same object (different angles).

    python example_multiview.py --images front.png side.png back.png --out sample.glb
    python example_multiview.py --images a.png b.png --mode multidiffusion --profile 8gb

The first image is the main view: make it the clearest, front-facing one.
`stochastic` costs the same as one image. `multidiffusion` runs the model once per
image at every step: slower, views agree more.
"""
import argparse
import os

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from trellis2.utils import vram_profiles

vram_profiles.apply_runtime_settings()

import time
import torch
from PIL import Image
import o_voxel


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', nargs='+', required=True, help='Two or more images of the same object.')
    parser.add_argument('--out', default='sample.glb')
    parser.add_argument('--model', default='microsoft/TRELLIS.2-4B')
    parser.add_argument('--profile', default='8gb', choices=list(vram_profiles.PROFILES))
    parser.add_argument('--mode', default='stochastic', choices=['stochastic', 'multidiffusion'])
    parser.add_argument('--faces', type=int, default=None)
    parser.add_argument('--texture-size', type=int, default=None, choices=[1024, 2048, 4096])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if len(args.images) < 2:
        parser.error('--images needs at least two images (use example_8gb.py for one).')

    profile = vram_profiles.get_profile(args.profile)
    glb_args = dict(profile['glb'])
    if args.faces is not None:
        glb_args['decimation_target'] = args.faces
    if args.texture_size is not None:
        glb_args['texture_size'] = args.texture_size

    pipeline = vram_profiles.load_pipeline(args.model, profile)
    images = [Image.open(p) for p in args.images]
    t0 = time.time()
    mesh = vram_profiles.run_with_fallback(
        pipeline, images, profile, seed=args.seed, multiview_mode=args.mode)[0]
    print(f'Generation from {len(images)} views ({args.mode}): {time.time() - t0:.1f}s, {vram_profiles.peak_memory_report()}')

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], verbose=True, **glb_args)
    glb.export(args.out, extension_webp=True)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
