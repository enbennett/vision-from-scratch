# Vision from Scratch

From-scratch Python implementations of classic image processing and computer vision algorithms in NumPy, OpenCV, scikit-image, and PyTorch.

Most core operations—luminance grayscale, masked histograms, contrast stretching, Otsu thresholding, the adaptive median filter, hybrid images, color structure tensors, Harris–Stephens corners, patch descriptors, feature matching, and adaptive background subtraction—are written by hand in NumPy and compared against library baselines where helpful.

Interactive browser versions of several of these, with sliders and equations, live on my website.

## Image processing

| # | Topic | Code | Key idea |
|---|---|---|---|
| 01 | [Grayscale and thresholding](image-processing/01-grayscale-thresholding) | `rgb2gray.py`, `gray2binary.py` | Luminance-weighted grayscale, $Y = 0.2989R + 0.5871G + 0.1140B$, then a global threshold |
| 02 | [Histograms and contrast stretching](image-processing/02-histograms-contrast-stretching) | `histogram.py`, `contrast.py` | Masked arbitrary-bin histograms and percentile-clipped linear contrast stretching |
| 03 | [Otsu thresholding](image-processing/03-otsu-thresholding) | `otsu.py` | Pick $t$ to maximize between-class variance $\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,[\mu_0(t) - \mu_1(t)]^2$ |
| 04 | [Noise and the adaptive median filter](image-processing/04-noise-filtering-adaptive-median) | `filtering.py` | Gaussian, median, and from-scratch adaptive median filtering with MSE scoring |
| 05 | [LoG blobs and k-means segmentation](image-processing/05-log-blobs-kmeans-segmentation) | `log_blobs_kmeans.py` | Scale-normalized Laplacian of Gaussian $\sigma^2 \nabla^2 G_\sigma$ blob detection and color/intensity k-means |
| 06 | [Watershed cell counting](image-processing/06-watershed-cell-counting) | `watershed_cells.py` | K-means mask → morphology → distance transform → marker-controlled watershed → cell-area histogram |
| 07 | [Geometric transforms and gradients](image-processing/07-geometric-transforms-gradients) | `transforms_gradients.py` | Affine warps (flip, rotate, scale, translate) and multi-scale gradient magnitude and orientation |

## Computer vision

| # | Topic | Code | Key idea |
|---|---|---|---|
| 01 | [Hybrid images and sharpening](computer-vision/01-hybrid-images) | `hybrid_images.ipynb` | Low frequencies of one image plus high frequencies of another, $H = G_\sigma * I_1 + (I_2 - G_\sigma * I_2)$; unsharp masking |
| 02 | [Color edges and the structure tensor](computer-vision/02-color-edges-structure-tensor) | `structure_tensor.ipynb` | Sum per-channel gradients into one color structure tensor $J = \sum_c \begin{bmatrix} I_{x,c}^2 & I_{x,c} I_{y,c} \\ I_{x,c} I_{y,c} & I_{y,c}^2 \end{bmatrix}$ |
| 03 | [Feature detection, description and matching](computer-vision/03-feature-detection-matching) | `feature_matching.ipynb` | Harris–Stephens corners, raw & illumination-normalized patch descriptors, and threshold / NN / Lowe's ratio matching |
| 04 | [CNN image classification](computer-vision/04-cnn-image-classification) | `Network1–3.ipynb` | Comparing depth, width, and class subsets on CIFAR-10 in PyTorch |
| 05 | [Semantic segmentation](computer-vision/05-semantic-segmentation) | `semantic_segmentation.ipynb` | Pretrained DeepLabV3-ResNet50 semantic segmentation inference in `torchvision` |
| 06 | [Background subtraction](computer-vision/06-background-subtraction) | `background_subtraction.ipynb` | Adaptive per-pixel background model sweeping learning rate $\alpha \in \{0.001, 0.01\}$ and threshold $T_m \in \{2, 3\}$ |

## Running the code

```bash
pip install -r requirements.txt
```

This repository contains **source code only**—no input images or datasets are bundled. Place your own test images in `../img/` relative to each module's `src/` folder (or update the paths at the top of each script/notebook):

- **Feature matching** expects sequences from the [Oxford Affine Covariant Regions](https://www.robots.ox.ac.uk/~vgg/research/affine/) benchmark in `computer-vision/03-feature-detection-matching/img/`.
- **CNN classification** downloads CIFAR-10 automatically via `torchvision`.
- **Background subtraction** expects video frames (e.g., CAVIAR) in `computer-vision/06-background-subtraction/img/`.
- A separate Sentinel-2 wildfire burned-area delineation project lives in its own repository (`sentinel2-burn-delineation`).
