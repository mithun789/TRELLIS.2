# Testing multi-view input on a GPU machine

Branch: `claude/multi-view-input` (normal TRELLIS.2 setup required).

```bash
git fetch origin && git checkout claude/multi-view-input
python -m pytest tests/test_multiview.py      # 14 passed (CPU, fake models)
```

## Prepare images
Take 2-4 images of ONE object from different angles (e.g. front, side, back, 3/4), same scale and
lighting. Put the clearest front view first. Transparent-background PNGs work best; otherwise
the background is removed automatically.

## 1. Baseline (single image)
```bash
python example_8gb.py --image front.png --out single.glb
```
Output should be identical to before this branch (same code path).

## 2. Multi-view, fast mode
```bash
python example_multiview.py --images front.png side.png back.png --out mv_stochastic.glb
```
Time should be about the same as single image. Compare the back/sides with `single.glb`:
they should follow your extra photos more closely.

## 3. Multi-view, slower mode
```bash
python example_multiview.py --images front.png side.png back.png --mode multidiffusion --out mv_multi.glb
```
Sampling takes roughly (number of images)x longer. On 8 GB, try 2 images first and watch for OOM.

## 4. App
```bash
python app.py
```
Upload the main image, open "Multi-view: more reference images", add the extra views, choose a
fusion mode, click Generate.

## Sanity check
Run it with the same image 3 times (`--images a.png a.png a.png`): the result should look like
the single-image result (the fusion of identical views is a no-op in the unit tests).

## Report back
- Tracebacks, OOM, timing for each mode and image count.
- Whether the result follows the extra views, or looks worse/muddled (try fewer views or the other mode).
- Known limit: no camera poses; if views are very different in lighting/scale, or the model reads a
  side view as a "front", the result can be inconsistent.
