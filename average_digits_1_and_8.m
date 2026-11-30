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
