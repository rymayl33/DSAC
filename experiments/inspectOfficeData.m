clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = config();

%% Load first frame

seqDir = fullfile(cfg.officeDataDir, 'seq-01');
frameName = 'frame-000000';

rgbPath = fullfile(seqDir, [frameName '.color.png']);
depthPath = fullfile(seqDir, [frameName '.depth.png']);
posePath = fullfile(seqDir, [frameName '.pose.txt']);

rgb = imread(rgbPath);
depth = imread(depthPath);
pose = readmatrix(posePath);

%% Inspect RGB

fprintf('\n========== RGB Image ==========\n');

fprintf('Dimensions: %s\n', mat2str(size(rgb)));
fprintf('Data type: %s\n', class(rgb));

%% Inspect depth

fprintf('\n========== Depth Image ==========\n');

fprintf('Dimensions: %s\n', mat2str(size(depth)));
fprintf('Data type: %s\n', class(depth));

fprintf('Minimum raw depth: %.2f\n', ...
    double(min(depth(:))));

fprintf('Maximum raw depth: %.2f\n', ...
    double(max(depth(:))));

% Expected invalid depth values
validMask = depth > 0 & depth < 65535;

validDepth = double(depth(validMask));

fprintf('Valid pixels: %d / %d\n', ...
    nnz(validMask), numel(depth));

fprintf('Valid depth percentage: %.2f%%\n', ...
    100 * nnz(validMask) / numel(depth));

fprintf('Minimum valid depth: %.2f\n', min(validDepth));
fprintf('Maximum valid depth: %.2f\n', max(validDepth));
fprintf('Median valid depth: %.2f\n', median(validDepth));

%% Convert depth to meters

depthMeters = double(depth) / cfg.officeDepthScale;
depthMeters(~validMask) = NaN;

%% Inspect pose

fprintf('\n========== Camera Pose ==========\n');

disp(pose);

R = pose(1:3, 1:3);
t = pose(1:3, 4);

fprintf('Rotation determinant: %.8f\n', det(R));

fprintf('Rotation orthogonality error: %.8f\n', ...
    norm(R' * R - eye(3), 'fro'));

fprintf('Translation vector:\n');
disp(t);

%% Visualize

figure('Name', 'Office Dataset Inspection', ...
    'Color', 'w');

subplot(1, 3, 1);
imshow(rgb);
title('RGB Image');

subplot(1, 3, 2);
imagesc(depthMeters);
axis image off;
colorbar;
title('Depth (meters)');

subplot(1, 3, 3);
imshow(validMask);
title('Valid Depth Pixels');

sgtitle('Office - Sequence 01 - Frame 000000');

fprintf('\nOffice data inspection complete.\n');