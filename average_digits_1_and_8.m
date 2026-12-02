%% Average pixel brightness for MNIST digits 1 and 8
% CSV layout: first column = label (1 or 8), then 784 pixel columns
% named "RxC" (row x column), ordered row by row: 1x1, 1x2, ..., 28x28.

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
