# 17 Computational photography

## Theory

- **Inpainting** fills a masked region from its surroundings. `INPAINT_TELEA` uses fast marching: it
  fills the hole from the boundary inward, each pixel a weighted average of known neighbours.
  `INPAINT_NS` follows isophotes (lines of equal intensity) into the hole using fluid-dynamics
  equations. Both work for thin scratches and text; large holes need exemplar or deep-learning methods.
- **Seamless (Poisson) cloning** pastes the *gradients* of the source instead of its pixels and solves
  a Poisson equation so the result matches the destination's colours along the mask boundary.
  `NORMAL_CLONE` keeps the source texture; `MIXED_CLONE` keeps whichever gradient is stronger at each
  pixel, so the destination texture shows through (good for text or logos on a wall).
- **Edge-preserving filters** (domain transform): `edgePreservingFilter`, `detailEnhance`,
  `stylization` and `pencilSketch` smooth within regions but not across edges. `sigma_s` sets the
  spatial extent, `sigma_r` how large an intensity jump counts as an edge.
- **Exposure fusion** (Mertens) blends a bracketed burst using per-pixel weights for contrast,
  saturation and well-exposedness, computed and blended in a Laplacian pyramid. Unlike true HDR it
  needs no camera response curve or exposure times and outputs a displayable image directly.

## Scripts

| Script | What it shows |
|---|---|
| `01_inpainting.py` | remove scratches and a date stamp; PSNR 12.8 -> 29.5 dB |
| `02_seamless_cloning.py` | copy-paste vs NORMAL vs MIXED clone |
| `03_stylization_and_cartoon.py` | pencil sketch, stylization, detail enhance, cartoon filter |
| `04_exposure_fusion.py` | three simulated exposures fused with Mertens |
