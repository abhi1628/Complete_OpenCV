# 06 Filtering: convolution, blurring, denoising, frequency domain

## Theory

### Convolution

A linear filter replaces each pixel by a weighted sum of its neighbours:
`dst(x, y) = sum_{i,j} K(i, j) * src(x + i, y + j)`. The weight grid `K` is the **kernel**.
(`cv2.filter2D` actually computes correlation - the kernel is not flipped - which only matters for
asymmetric kernels.)

- Kernel weights summing to **1** keep the overall brightness (blur, sharpen).
- Weights summing to **0** respond only to change (edge detectors).
- `ddepth=-1` keeps the input type and clips; use `cv2.CV_32F` when results can be negative.

| Kernel | Effect |
|---|---|
| box `ones(k,k)/k^2` | average, blurs equally in all directions |
| Gaussian | weights fall off with distance; the natural low-pass filter, separable (fast) |
| sharpen `[[0,-1,0],[-1,5,-1],[0,-1,0]]` | identity + Laplacian, boosts edges |
| emboss, outline | directional and isotropic derivatives |

**Unsharp masking** sharpens with `img + amount * (img - blur(img))`, the method used by photo editors.

### Non-linear filters

- **Median** takes the median of the window. It removes salt-and-pepper noise completely while keeping
  edges, which no linear filter can do.
- **Bilateral** weights neighbours by spatial distance *and* intensity difference, so it smooths flat
  regions but not across edges. Slow for large `d`.
- **Non-local means** (`fastNlMeansDenoising[Colored]`) averages pixels whose surrounding *patches*
  look alike anywhere in a search window. Best quality, slowest.

### Measuring quality

PSNR = `10 log10(255^2 / MSE)` in dB; higher is closer to the clean image. Roughly: > 30 dB good,
< 20 dB visibly damaged. `cv2.PSNR(a, b)` computes it.

### Frequency domain

The 2-D Fourier transform (`cv2.dft`) writes an image as a sum of sinusoids. Low frequencies are smooth
shapes, high frequencies are edges and noise. Multiplying the spectrum by a mask and transforming back
filters the image: a low-pass mask blurs, a high-pass mask keeps edges. A hard-edged (ideal) mask
causes ringing; a Gaussian mask does not. Convolution in space equals multiplication in frequency, which
is why large kernels are computed through the DFT.

## Scripts

| Script | What it shows |
|---|---|
| `01_convolution_kernels.py` | `filter2D` with box, sharpen, emboss, outline, motion blur; unsharp mask |
| `02_blurring.py` | `blur`, `GaussianBlur`, `medianBlur`, `bilateralFilter`, `boxFilter` |
| `03_noise_and_denoising.py` | Gaussian and salt-and-pepper noise, which filter fixes which (PSNR) |
| `04_frequency_domain.py` | magnitude spectrum, ideal vs Gaussian low-pass, high-pass |
