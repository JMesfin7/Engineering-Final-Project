# Telling Handwritten 1s from 8s by Pixel Brightness

ENGE 1215 Final Project

## Team

- Jonathan Mesfin
- Marques Webster
- Al-Farouq Mohamed

## Data source

MNIST handwritten digit database, test set, in CSV form from Kaggle.
Only the images labelled 1 or 8 are included: 2,109 images (1,135 ones and 974 eights).

## Input file

`mnist_test_labels_1_and_8.csv` must be in the same folder as the script.

- Row 1 is a header row.
- Column 1 is the label (1 or 8).
- Columns 2–785 are the 784 pixel brightness values (0 = black, 255 = white) of a 28×28 image.
  They are named `RxC` (row x column) and ordered row by row: `1x1, 1x2, ..., 1x28, 2x1, ..., 28x28`.

## Dependencies

- MATLAB R2019a or newer (the script uses `readmatrix`). Tested on MATLAB R2026b.
- No toolboxes needed. Logistic regression is written by hand, so the
  Statistics and Machine Learning Toolbox is not required.

## How to run

1. Put `average_digits_1_and_8.m` and `mnist_test_labels_1_and_8.csv` in the same folder.
2. Open the script in MATLAB and click **Run**, or type `average_digits_1_and_8`
   in the Command Window from that folder.
3. Expected output (takes a few seconds):
   - **Command Window:** the number of 1s and 8s, the closest-average accuracy (93.8%)
     with its mistake counts, and the logistic regression accuracy (94.5%).
   - **Figure 1:** the average 1 and average 8 as images.
   - **Figure 2:** the logistic regression graph (probability an image is an 8 vs its score,
     with the decision boundary).

## What the script does

1. Averages the brightness at each pixel for all 1s and all 8s.
2. Splits the images 70% training / 30% testing (fixed seed, so results repeat).
3. Classifies each test image by which average it is closer to.
4. Fits a logistic regression on that closeness score and graphs it.
