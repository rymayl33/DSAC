clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = config();

rng(cfg.seed);

%% Disable corruption for geometry verification

cfg.noiseStd = 0;
cfg.outlierRatio = 0;

sequence = 1;
frameIdx = 0;

frame = loadOfficeFrame(cfg, sequence, frameIdx);

scene = generateOfficeScene(cfg, sequence, frameIdx);

%% Verify geometry

projected = projectPoints( ...
    scene.worldPoints, ...
    scene.K, ...
    scene.R, ...
    scene.t);

errors = vecnorm( ...
    projected - scene.imagePoints, 2, 2);

fprintf('\n========== Office Geometry Test ==========\n');

fprintf('Sequence: %02d\n', sequence);
fprintf('Frame: %06d\n', frameIdx);

fprintf('Correspondences: %d\n', ...
    size(scene.worldPoints, 1));

fprintf('Mean reprojection error: %.10f px\n', ...
    mean(errors));

fprintf('Maximum reprojection error: %.10f px\n', ...
    max(errors));

fprintf('Rotation determinant: %.10f\n', ...
    det(scene.R));

fprintf('Rotation orthogonality error: %.10f\n', ...
    norm(scene.R' * scene.R - eye(3), 'fro'));

%% Verify camera center

estimatedCenter = -scene.R' * scene.t;

centerError = norm(estimatedCenter - frame.tcw);

fprintf('Camera center error: %.10f m\n', centerError);

%% Assertions

assert(max(errors) < 1e-6, ...
    'Reprojection verification failed.');

assert(centerError < 1e-6, ...
    'Camera center verification failed.');

%% Visualize

figure('Name', 'Office Geometry Verification', ...
    'Color', 'w');

subplot(1, 3, 1);

imshow(frame.rgb);
title('RGB Reference');

subplot(1, 3, 2);

imagesc(frame.depth);
axis image off;
colorbar;
hold on;

scatter(scene.imagePoints(:,1) + 1, ...
        scene.imagePoints(:,2) + 1, ...
        10, 'r', 'filled');

title('Sampled Depth Pixels');

subplot(1, 3, 3);

scatter3( ...
    scene.worldPoints(:,1), ...
    scene.worldPoints(:,2), ...
    scene.worldPoints(:,3), ...
    15, scene.worldPoints(:,3), 'filled');

hold on;

scatter3( ...
    scene.cameraCenter(1), ...
    scene.cameraCenter(2), ...
    scene.cameraCenter(3), ...
    100, 'r', 'filled');

axis equal;
grid on;
view(3);

xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');

title('Office 3D World Points');

sgtitle('Office Geometry Verification');

fprintf('\nOffice geometry test passed.\n');