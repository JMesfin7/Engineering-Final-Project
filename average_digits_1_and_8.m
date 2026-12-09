%% Telling Handwritten 1s from 8s by Pixel Brightness
% ENGE 1215 Final Project
%
% TEAM
%   Jonathan Mesfin
%   Marques Webster
%   Al-Farouq Mohamed
%
% DATA SOURCE
%   MNIST handwritten digit database, test set, in CSV form from Kaggle.
%   Only the images labelled 1 or 8 are included (2,109 images:
%   1,135 ones and 974 eights).
%
% INPUT FILE
%   mnist_test_labels_1_and_8.csv  (must be in the same folder as this script)
%   - Row 1 is a header row.
%   - Column 1 is the label (1 or 8).
%   - Columns 2-785 are the 784 pixel brightness values (0 = black,
%     255 = white) of a 28x28 image, named "RxC" (row x column) and
%     ordered row by row: 1x1, 1x2, ..., 1x28, 2x1, ..., 28x28.
%
% DEPENDENCIES
%   - MATLAB R2019a or newer (uses readmatrix). Tested on MATLAB R2026b.
%   - No toolboxes needed. Logistic regression is written by hand, so the
%     Statistics and Machine Learning Toolbox is not required.
%
% HOW TO RUN
%   1. Put this script and mnist_test_labels_1_and_8.csv in the same folder.
%   2. Open the script in MATLAB and click Run (or type
%      average_digits_1_and_8 in the Command Window from that folder).
%   3. Expected output (takes a few seconds):
%      - Command Window: the number of 1s and 8s, the closest-average
%        accuracy (93.8%) with its mistake counts, and the logistic
%        regression accuracy (94.5%).
%      - Figure 1: the average 1 and average 8 as images.
%      - Figure 2: the logistic regression graph (probability an image
%        is an 8 vs its score, with the decision boundary).
%
% WHAT THE SCRIPT DOES
%   1. Averages the brightness at each pixel for all 1s and all 8s.
%   2. Splits the images 70% training / 30% testing (fixed seed).
%   3. Classifies each test image by which average it is closer to.
%   4. Fits a logistic regression on that closeness score and graphs it.

clear; clc;

% ---- Import data ----
% The CSV sits in the same folder as this script.
scriptDir = fileparts(mfilename('fullpath'));
filename  = fullfile(scriptDir, 'mnist_test_labels_1_and_8.csv');
data = readmatrix(filename, 'NumHeaderLines', 1);   % skip the header row

labels = data(:, 1);        % digit labels
pixels = data(:, 2:end);    % N x 784 pixel values

% ---- Average brightness at each pixel location ----
avg1 = mean(pixels(labels == 1, :), 1);   % 1 x 784, average of all 1's
avg8 = mean(pixels(labels == 8, :), 1);   % 1 x 784, average of all 8's

% Same averages as 28x28 images. Pixels are stored row-by-row, but MATLAB
% reshape fills column-by-column, so reshape then transpose.
avg1_img = reshape(avg1, 28, 28)';
avg8_img = reshape(avg8, 28, 28)';

fprintf('Number of 1''s: %d\n', sum(labels == 1));
fprintf('Number of 8''s: %d\n', sum(labels == 8));

% ---- Optional: show the average images ----
figure;
subplot(1, 2, 1);
imagesc(avg1_img); colormap gray; axis image off; colorbar;
title('Average "1"');

subplot(1, 2, 2);
imagesc(avg8_img); colormap gray; axis image off; colorbar;
title('Average "8"');

%% Classification test: can brightness tell a 1 from an 8?

% ---- 1. Split the images into a training set and a test set ----
rng(1);                              % same random split every run
n        = numel(labels);
order    = randperm(n);              % shuffle the image numbers
nTrain   = round(0.7 * n);           % 70% for training
trainIdx = order(1:nTrain);
testIdx  = order(nTrain+1:end);      % 30% for testing

% ---- 2. Build the averages from the TRAINING images only ----
trainLabels = labels(trainIdx);
trainPixels = pixels(trainIdx, :);
train_avg1  = mean(trainPixels(trainLabels == 1, :), 1);
train_avg8  = mean(trainPixels(trainLabels == 8, :), 1);

% ---- 3. Classify each TEST image by the closer average ----
testLabels = labels(testIdx);
testPixels = pixels(testIdx, :);

dist1 = sum((testPixels - train_avg1).^2, 2);   % distance to average 1
dist8 = sum((testPixels - train_avg8).^2, 2);   % distance to average 8

predicted = 8 * ones(size(testLabels));          % start by guessing 8
predicted(dist1 < dist8) = 1;                    % switch to 1 where closer

% ---- 4. Score the guesses ----
accuracy = mean(predicted == testLabels) * 100;
fprintf('\nAccuracy on %d test images: %.1f%%\n', numel(testLabels), accuracy);

% Confusion counts: what was it, and what did we call it?
fprintf('1 called 1: %d   1 called 8: %d\n', ...
    sum(testLabels==1 & predicted==1), sum(testLabels==1 & predicted==8));
fprintf('8 called 8: %d   8 called 1: %d\n', ...
    sum(testLabels==8 & predicted==8), sum(testLabels==8 & predicted==1));

%% Logistic regression: probability that an image is an 8
% Each image gets ONE number (a "score"): how much closer it is to the
% average 8 than to the average 1. Logistic regression then fits an
% S-shaped curve that turns that score into a probability of being an 8.

% ---- 1. One score per image, using the TRAINING averages ----
trainDist1 = sum((trainPixels - train_avg1).^2, 2);
trainDist8 = sum((trainPixels - train_avg8).^2, 2);
trainScore = trainDist1 - trainDist8;      % > 0 means closer to the average 8
testScore  = dist1 - dist8;                % same score for the test images

% Standardize (mean 0, std 1) so the fitting works on sensible numbers
mu = mean(trainScore);
sd = std(trainScore);
xTrain = (trainScore - mu) / sd;
xTest  = (testScore  - mu) / sd;

yTrain = double(trainLabels == 8);         % 1 = it's an 8, 0 = it's a 1
yTest  = double(testLabels  == 8);

% ---- 2. Fit the logistic curve p = 1 / (1 + exp(-(b0 + b1*x))) ----
% Gradient descent: nudge b0 and b1 to make the curve fit the training
% labels better, repeated many times.
sigmoid = @(z) 1 ./ (1 + exp(-z));
b0 = 0;  b1 = 0;  learnRate = 0.5;
for iter = 1:5000
    p  = sigmoid(b0 + b1 * xTrain);        % current predicted probabilities
    b0 = b0 - learnRate * mean(p - yTrain);
    b1 = b1 - learnRate * mean((p - yTrain) .* xTrain);
end

% ---- 3. Classify the test images: probability > 0.5 means "8" ----
pTest = sigmoid(b0 + b1 * xTest);
logisticPred = 1 + 7 * (pTest > 0.5);      % 1 or 8
logisticAcc  = mean(logisticPred == testLabels) * 100;
fprintf('\nLogistic regression accuracy on %d test images: %.1f%%\n', ...
    numel(testLabels), logisticAcc);

xBoundary = -b0 / b1;                      % score where p = 0.5

% ---- 4. Graph ----
figure;
hold on;
jitter = 0.03 * randn(size(yTest));        % spread the dots so they don't overlap
scatter(xTest(yTest == 0), yTest(yTest == 0) + jitter(yTest == 0), 15, ...
    [0.00 0.45 0.74], 'filled', 'MarkerFaceAlpha', 0.4);
scatter(xTest(yTest == 1), yTest(yTest == 1) + jitter(yTest == 1), 15, ...
    [0.85 0.33 0.10], 'filled', 'MarkerFaceAlpha', 0.4);

xCurve = linspace(min(xTest), max(xTest), 300);
plot(xCurve, sigmoid(b0 + b1 * xCurve), 'Color', [0.30 0.65 0.20], 'LineWidth', 2.5);
yline(0.5, '--', 'p = 0.5');
xline(xBoundary, ':', 'Decision boundary', 'LineWidth', 1.5);

ylim([-0.15 1.15]);
xlabel('Score: closer to average 1  \leftarrow   \rightarrow  closer to average 8 (standardized)');
ylabel('Probability the image is an 8');
title(sprintf('Logistic regression, 1 vs 8 (test accuracy %.1f%%)', logisticAcc));
legend({'Actual 1', 'Actual 8', 'Fitted logistic curve'}, 'Location', 'southeast');
grid on;
hold off;
