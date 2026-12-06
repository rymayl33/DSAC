clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

rng(cfg.seed);

sequence = 1;
frameIdx = 0;

%% Test 1: Noise-free PnP

fprintf('\n========== Office PnP Test ==========\n');

cleanCfg = cfg;

cleanCfg.noiseStd = 0;
cleanCfg.outlierRatio = 0;

cleanScene = generateOfficeScene( ...
    cleanCfg, sequence, frameIdx);

intrinsics = cameraIntrinsics( ...
    [cfg.fx, cfg.fy], ...
    [cfg.cx, cfg.cy], ...
    [cfg.imageHeight, cfg.imageWidth]);

[worldPose, ~, status] = estworldpose( ...
    cleanScene.imagePoints, ...
    cleanScene.worldPoints, ...
    intrinsics);

assert(status == 0, 'Office PnP failed.');

extrinsics = invert(worldPose);

R = extrinsics.R;
t = extrinsics.Translation(:);

[rotError, transError, loss] = poseError( ...
    R, t, cleanScene.R, cleanScene.t);

fprintf('Rotation error: %.8f degrees\n', rotError);
fprintf('Translation error: %.8f cm\n', 100 * transError);
fprintf('Pose loss: %.8f\n', loss);

assert(rotError < 0.01, ...
    'Unexpected PnP rotation error.');

assert(transError < 1e-3, ...
    'Unexpected PnP translation error.');

fprintf('Office PnP test passed.\n');

%% Test 2: Corrupted correspondences

fprintf('\n========== Office RANSAC Test ==========\n');

cfg.noiseStd = 1.5;
cfg.outlierRatio = 0.3;

rng(cfg.seed);

scene = generateOfficeScene( ...
    cfg, sequence, frameIdx);

fprintf('Sequence: %02d\n', sequence);
fprintf('Frame: %06d\n', frameIdx);

fprintf('Correspondences: %d\n', cfg.numPoints);

fprintf('Ground-truth inliers: %d\n', ...
    nnz(scene.inlierMask));

fprintf('Ground-truth outliers: %d\n', ...
    nnz(~scene.inlierMask));

fprintf('Noise standard deviation: %.2f px\n', ...
    cfg.noiseStd);

%% Generate hypotheses

tic;

[hypotheses, generationStats] = ...
    generateDiverseHypotheses(scene, cfg);

generationTime = toc;

H = numel(hypotheses);

assert(H > 0, 'No valid hypotheses generated.');

fprintf('Hypothesis generation time: %.4f s\n', ...
    generationTime);

%% Analyze hypothesis quality

poseLosses = zeros(1, H);
rotationErrors = zeros(1, H);
translationErrors = zeros(1, H);

for i = 1:H

    [rotationErrors(i), ...
     translationErrors(i), ...
     poseLosses(i)] = poseError( ...
        hypotheses(i).R, ...
        hypotheses(i).t, ...
        scene.R, ...
        scene.t);

end

successfulHypotheses = ...
    rotationErrors < cfg.rotationThreshold & ...
    translationErrors < cfg.translationThreshold;

fprintf('\n========== Hypothesis Statistics ==========\n');

fprintf('Number of hypotheses: %d\n', H);
fprintf('Minimum pose loss: %.4f\n', min(poseLosses));
fprintf('Maximum pose loss: %.4f\n', max(poseLosses));
fprintf('Mean pose loss: %.4f\n', mean(poseLosses));
fprintf('Median pose loss: %.4f\n', median(poseLosses));

fprintf('Successful hypotheses: %d / %d\n', ...
    nnz(successfulHypotheses), H);

fprintf('Successful hypothesis percentage: %.2f%%\n', ...
    100 * mean(successfulHypotheses));

%% Classical RANSAC

[bestHypothesis, scores, bestIdx] = ...
    classicalRANSAC(hypotheses, cfg);

[rotError, transError, loss] = poseError( ...
    bestHypothesis.R, ...
    bestHypothesis.t, ...
    scene.R, ...
    scene.t);

predictedInliers = ...
    bestHypothesis.errors < cfg.inlierThreshold;

classificationAccuracy = ...
    mean(predictedInliers(:) == scene.inlierMask(:));

success = ...
    rotError < cfg.rotationThreshold && ...
    transError < cfg.translationThreshold;

fprintf('\n========== Before Refinement ==========\n');

fprintf('Selected hypothesis: %d\n', bestIdx);
fprintf('Maximum inlier score: %d\n', max(scores));

fprintf('Rotation error: %.6f degrees\n', rotError);
fprintf('Translation error: %.6f cm\n', 100 * transError);
fprintf('Pose loss: %.6f\n', loss);

fprintf('Inlier classification accuracy: %.2f%%\n', ...
    100 * classificationAccuracy);

fprintf('Localization success: %d\n', success);

%% Refine selected pose

refinedHypothesis = refinePose( ...
    bestHypothesis, scene, cfg);

[refinedRotError, refinedTransError, refinedLoss] = ...
    poseError( ...
        refinedHypothesis.R, ...
        refinedHypothesis.t, ...
        scene.R, ...
        scene.t);

refinedInliers = ...
    refinedHypothesis.errors < cfg.inlierThreshold;

refinedAccuracy = ...
    mean(refinedInliers(:) == scene.inlierMask(:));

refinedSuccess = ...
    refinedRotError < cfg.rotationThreshold && ...
    refinedTransError < cfg.translationThreshold;

fprintf('\n========== After Refinement ==========\n');

fprintf('Rotation error: %.6f degrees\n', ...
    refinedRotError);

fprintf('Translation error: %.6f cm\n', ...
    100 * refinedTransError);

fprintf('Pose loss: %.6f\n', refinedLoss);

fprintf('Inlier classification accuracy: %.2f%%\n', ...
    100 * refinedAccuracy);

fprintf('Localization success: %d\n', refinedSuccess);

fprintf('Pose loss reduction: %.2f%%\n', ...
    100 * (loss - refinedLoss) / max(loss, eps));

%% Visualize results

figure('Name', 'Office RANSAC Results', ...
    'Color', 'w');

subplot(2, 2, 1);

histogram(scores);
xlabel('Inlier count');
ylabel('Number of hypotheses');
title('Hypothesis Inlier Scores');
grid on;

subplot(2, 2, 2);

histogram(log10(max(poseLosses, eps)));
hold on;

xline(log10(5), '--r', 'Success threshold');

xlabel('Log_{10} pose loss');
ylabel('Number of hypotheses');
title('Hypothesis Pose Loss Distribution');
grid on;

subplot(2, 2, 3);

bar([loss, refinedLoss]);

xticklabels({'Before', 'After'});
ylabel('Pose loss');
title('Effect of Pose Refinement');
grid on;

subplot(2, 2, 4);

scatter3( ...
    scene.cleanWorldPoints(:,1), ...
    scene.cleanWorldPoints(:,2), ...
    scene.cleanWorldPoints(:,3), ...
    10, 'k', 'filled');

hold on;

gtCenter = scene.cameraCenter;

estimatedCenter = ...
    -bestHypothesis.R' * bestHypothesis.t;

refinedCenter = ...
    -refinedHypothesis.R' * refinedHypothesis.t;

scatter3(gtCenter(1), gtCenter(2), gtCenter(3), ...
    100, 'g', 'filled');

scatter3(estimatedCenter(1), ...
         estimatedCenter(2), ...
         estimatedCenter(3), ...
         80, 'r', 'filled');

scatter3(refinedCenter(1), ...
         refinedCenter(2), ...
         refinedCenter(3), ...
         60, 'b', 'filled');

legend('Scene points', ...
       'Ground truth', ...
       'RANSAC', ...
       'Refined RANSAC');

axis equal;
grid on;
view(3);

xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');

title('Estimated Camera Positions');

sgtitle('Office Classical RANSAC');

%% Save results separately from synthetic results

outputDir = fullfile(projectRoot, 'results', 'office');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

save(fullfile(outputDir, 'officeRANSAC_test.mat'), ...
    'cfg', ...
    'scene', ...
    'hypotheses', ...
    'generationStats', ...
    'generationTime', ...
    'scores', ...
    'poseLosses', ...
    'rotationErrors', ...
    'translationErrors', ...
    'successfulHypotheses', ...
    'bestHypothesis', ...
    'bestIdx', ...
    'rotError', ...
    'transError', ...
    'loss', ...
    'success', ...
    'classificationAccuracy', ...
    'refinedHypothesis', ...
    'refinedRotError', ...
    'refinedTransError', ...
    'refinedLoss', ...
    'refinedSuccess', ...
    'refinedAccuracy');

fprintf('\nOffice RANSAC test complete.\n');