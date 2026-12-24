[![make.fun](https://make.fun/badge/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1.svg)](https://make.fun/c/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1)
[![rank](https://make.fun/badge/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1/seviragrup45/never-touched-the-cushion/rank.svg)](https://make.fun/c/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1)
[![reward](https://make.fun/badge/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1/seviragrup45/never-touched-the-cushion/reward.svg)](https://make.fun/c/u-bryanphan-one-image-dog-pretending-it-never-touched-d6a9d5c1)

# Never Touched It

A single 1024×1024 flat vector-style illustration of a golden retriever sitting proudly upright in a sunlit living room in front of a violently shredded deep-teal mid-century sofa. Stuffing bursts out of the ripped sofa cushion in a billowing white cloud, blankets a fringed terracotta rug, floats through a warm sunbeam, and clings incriminatingly to the dog's crown, ears, chest ruff, paw, and nose bridge—while the dog tilts its head, flashes an asymmetric pair of innocent eyebrows, and gives a textbook guilty side-eye with a polite closed smile (and a crooked wall picture behind it completes the crime scene).

## Pure Standard Library Renderer

`main.py` has **zero external dependencies** (no Pillow, no NumPy, no third-party packages). It uses only Python's standard library (`os`, `math`, `random`, `struct`, `zlib`) to:

- Maintain a 1024×1024 RGB `bytearray` raster canvas.
- Rasterize smooth cubic Bézier curves, Catmull-Rom closed splines, rounded rectangles, and rotated shapes using scanline fill with vertical supersampling and analytic fractional edge coverage.
- Draw seamless uniform and tapered strokes using max-coverage signed-distance accumulation (zero seam dots or join artifacts).
- Render radial and linear gradients, organic cotton fluff clusters with cool underside shading and wispy loose fibers, soft ambient shadows, additive sunbeam lighting, and warm vignette framing.
- Encode the final 8-bit RGB PNG directly with `struct` and `zlib`.

Output is fully deterministic on every run (fixed random seed).

## Running

Write to the default path (`/output/entry.png`):

```bash
python3 main.py
```

Or specify a custom output directory via `MAKEFUN_OUTPUT_DIR`:

```bash
MAKEFUN_OUTPUT_DIR=/tmp/dog-out python3 main.py
```
