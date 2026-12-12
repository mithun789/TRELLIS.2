# Testing smart low poly on a GPU machine

Needs the normal TRELLIS.2 setup (see README). Branch: `claude/smart-low-poly`.

```bash
git fetch origin && git checkout claude/smart-low-poly
python -m pytest tests            # CPU-only analysis tests, should show 11 passed
```

## 1. Manual mode
```bash
python example_8gb.py --image assets/example_image/T.png --faces 8k --out manual.glb
```
Expect: log shows the count; final line `Saved manual.glb (~8000 faces, ...)`.
Open `manual.glb` in Blender/any viewer: ~8k triangles, surface detail still visible (normal map).
Also try `--faces 3000` and `--faces 30000`.

## 2. Auto mode
```bash
python example_8gb.py --image assets/example_image/T.png --faces auto --platform mobile --out auto_mobile.glb
python example_8gb.py --image assets/example_image/T.png --faces auto --platform vr     --out auto_vr.glb
```
Expect: a line `Auto face budget: N faces (complexity X, K parts, range lo-hi)` with N inside the
platform range (mobile 2k-15k, vr 5k-40k, desktop 10k-150k). Run it on 2-3 very different
images (simple object vs. character with limbs): the complex one should get more faces.

## 3. App
```bash
python app.py     # or TRELLIS2_VRAM_PROFILE=8gb python app.py
```
Generate, then switch "Face count mode" between Manual (slider) and Auto (platform dropdown),
click Extract GLB. In Auto, a toast reports the chosen face count.

## What to report back
- Any crash (paste the traceback), especially in `to_glb` near "Auto face budget".
- Whether auto counts feel too high/low. The thresholds are in `o-voxel/o_voxel/smart_lowpoly.py`
  (`_IMC_LOW`, `_IMC_HIGH`) and were only tuned on synthetic shapes.
- Time of the complexity analysis (should be a few seconds even for ~1M faces).
