# 18 Classical machine learning with `cv2.ml`

## Theory

OpenCV's `ml` module trains small classical models directly on NumPy arrays (`float32` samples, one
per row with `cv2.ml.ROW_SAMPLE`). The data set here is `data/digits.png`: 5,000 handwritten digits,
20x20 pixels each, 500 per class.

- **k-Nearest Neighbours** stores the training set and labels a sample by majority vote of its k
  closest training samples (Euclidean distance). No training cost, slow prediction, sensitive to
  feature scaling. Raw pixels give about 94 % here.
- **Support Vector Machines** find the maximum-margin boundary between classes; the RBF kernel
  `exp(-gamma ||x - y||^2)` makes it non-linear. `C` trades margin width for training errors.
- **Features matter more than the classifier.** Deskewing (straightening slanted digits with image
  moments) plus HOG-style gradient histograms (64 numbers) beat 400 raw pixels with the same SVM.
- **PCA** finds the orthogonal directions of largest variance in data. Applied to the pixel
  coordinates of an object, the first eigenvector is its main axis, giving orientation without
  fitting a model.

For anything larger, use scikit-learn or a deep learning framework and run the exported model with
`cv2.dnn` (topic 15).

## Scripts

| Script | What it shows |
|---|---|
| `01_knn_digits.py` | kNN accuracy for k = 1, 3, 5, 7 and the digits it confuses |
| `02_svm_hog_digits.py` | SVM on raw pixels vs HOG vs deskew + HOG, confusion matrix |
| `03_pca_orientation.py` | object orientation from `PCACompute2` |
