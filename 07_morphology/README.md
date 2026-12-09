# 07 Morphology

## Theory

Morphological operations probe a (usually binary) image with a small shape, the **structuring
element** (SE), created with `cv2.getStructuringElement(MORPH_RECT | MORPH_ELLIPSE | MORPH_CROSS, size)`.

| Operation | Definition | Effect on white objects |
|---|---|---|
| erosion | min over the SE window | shrinks, removes specks smaller than the SE, separates touching blobs |
| dilation | max over the SE window | grows, fills small gaps, joins nearby parts |
| opening | erode then dilate | removes small white noise, keeps the size of larger objects |
| closing | dilate then erode | fills small black holes and gaps |
| gradient | dilate - erode | outline of the objects |
| top-hat | img - opening | small bright details on a varying background |
| black-hat | closing - img | small dark details (text on paper, scratches) |

On gray images erosion and dilation are min and max filters, so the same functions work there.

The **shape** of the SE matters: a long horizontal line (`(w, 1)`) only survives where the image has
horizontal runs at least that long, which lets opening pick out table rules or music staves
(`03_extract_lines.py`). Repeating an operation (`iterations=n`) is like using a larger SE.

## Scripts

| Script | What it shows |
|---|---|
| `01_erode_dilate.py` | erosion and dilation on text, pixel counts |
| `02_opening_closing_and_more.py` | opening, closing, gradient, black-hat; the three SE shapes |
| `03_extract_lines.py` | horizontal/vertical line extraction, removing staff lines from sheet music |

## Pitfalls

Morphology treats **white as foreground**. Invert dark-on-light images first.
