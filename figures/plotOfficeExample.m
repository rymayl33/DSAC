clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

style = paperPlotStyle();

cfg = officeConfig();

outputDir = fullfile(projectRoot, 'paper', 'figures');

%% Load saved RANSAC experiment

resultPath = fullfile(projectRoot, ...
    'results', 'office', 'officeRANSAC_test.mat');

data = load(resultPath);

scene = data.scene;
hypotheses = data.hypotheses;

%% Recover classical RANSAC selection

[bestHypothesis, scores, bestIdx] = ...
    classicalRANSAC(hypotheses, cfg);

%% Recover refined hypothesis

if isfield(data, 'refinedHypothesis')

    refinedHypothesis = data.refinedHypothesis;

else

    % Fallback if the refined pose was not saved.
    rng(cfg.seed);
    refinedHypothesis = refinePose( ...
        bestHypothesis, scene, cfg);

end

%% Load original Office frame

frame = loadOfficeFrame( ...
    cfg, scene.sequence, scene.frameIdx);

%% Correspondences and inlier masks

% Convert zero-based image coordinates to MATLAB
% image coordinates for visualization.

imagePoints = scene.imagePoints + 1;

trueInliers = logical(scene.inlierMask(:));

predictedInliers = ...
    bestHypothesis.errors(:) < cfg.inlierThreshold;

refinedInliers = ...
    refinedHypothesis.errors(:) < cfg.inlierThreshold;

classificationAccuracy = ...
    100 * mean(predictedInliers == trueInliers);

% Improve depth image contrast for visualization.
validDepth = frame.depth(isfinite(frame.depth));

depthLimits = prctile(validDepth, [2, 98]);

depthColormap = flipud(gray(256));

%% Pose errors

[rawRot, rawTrans, rawLoss] = poseError( ...
    bestHypothesis.R, bestHypothesis.t, ...
    scene.R, scene.t);

[refinedRot, refinedTrans, refinedLoss] = poseError( ...
    refinedHypothesis.R, refinedHypothesis.t, ...
    scene.R, scene.t);

%% Create figure

fig = figure( ...
    'Color', 'white', ...
    'Units', 'inches', ...
    'Position', [1, 1, style.doubleWidth, 5.2]);

layout = tiledlayout(2, 2, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

inlierColor = [0.00, 0.60, 0.25];
outlierColor = [0.85, 0.10, 0.10];

%% (a) Ground-truth correspondences

ax1 = nexttile;

% Use depth rather than RGB because the
% correspondences are in depth-camera coordinates.

hDepth = imagesc(ax1, frame.depth);
hDepth.AlphaData = isfinite(frame.depth);

axis(ax1, 'image');
axis(ax1, 'off');

ax1.Color = 'white';

colormap(ax1, depthColormap);
clim(ax1, depthLimits);

hold(ax1, 'on');

h1 = scatter(ax1, ...
    imagePoints(trueInliers, 1), ...
    imagePoints(trueInliers, 2), ...
    14, inlierColor, 'filled', ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 0.3);

h2 = scatter(ax1, ...
    imagePoints(~trueInliers, 1), ...
    imagePoints(~trueInliers, 2), ...
    20, outlierColor, 'x', ...
    'LineWidth', 0.9);

title(ax1, '(a) Ground-truth correspondences');

legend(ax1, [h1, h2], ...
    {'Inlier', 'Outlier'}, ...
    'Location', 'southoutside', ...
    'Orientation', 'horizontal');

%% (b) RANSAC inlier classification

ax2 = nexttile;

hDepth = imagesc(ax2, frame.depth);
hDepth.AlphaData = isfinite(frame.depth);

axis(ax2, 'image');
axis(ax2, 'off');

ax2.Color = 'white';

colormap(ax2, depthColormap);
clim(ax2, depthLimits);

hold(ax2, 'on');

h1 = scatter(ax2, ...
    imagePoints(predictedInliers, 1), ...
    imagePoints(predictedInliers, 2), ...
    14, inlierColor, 'filled', ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 0.3);

h2 = scatter(ax2, ...
    imagePoints(~predictedInliers, 1), ...
    imagePoints(~predictedInliers, 2), ...
    20, outlierColor, 'x', ...
    'LineWidth', 0.9);

title(ax2, sprintf( ...
    '(b) RANSAC classification (%.1f%%)', ...
    classificationAccuracy));

legend(ax2, [h1, h2], ...
    {'Estimated inlier', 'Estimated outlier'}, ...
    'Location', 'southoutside', ...
    'Orientation', 'horizontal');

%% (c) Hypothesis scoring

ax3 = nexttile;

hold(ax3, 'on');

plot(ax3, 1:numel(scores), scores, '.', ...
    'Color', [0.45, 0.45, 0.45], ...
    'MarkerSize', 6);

plot(ax3, bestIdx, scores(bestIdx), ...
    'p', ...
    'MarkerSize', 10, ...
    'MarkerFaceColor', [1.0, 0.75, 0.15], ...
    'MarkerEdgeColor', 'black', ...
    'LineWidth', 0.8);

yline(ax3, max(scores), '--', ...
    sprintf('%d inliers', max(scores)), ...
    'Color', [0.35, 0.35, 0.35], ...
    'LabelHorizontalAlignment', 'right', ...
    'LabelVerticalAlignment', 'top', ...
    'FontSize', 9);

xlabel(ax3, 'Hypothesis index');
ylabel(ax3, 'Inlier count');

title(ax3, '(c) Classical hypothesis scoring');

xlim(ax3, [1, numel(scores)]);
ylim(ax3, [0, size(scene.imagePoints, 1)]);

grid(ax3, 'on');

%% (d) Pose refinement

ax4 = nexttile;

values = [rawLoss, refinedLoss];

b = bar(ax4, values, ...
    'FaceColor', 'flat', ...
    'BarWidth', 0.55);

b.CData = [
    style.ransac
    style.logDSACRefined
];

b.EdgeColor = 'none';

set(ax4, ...
    'XTick', [1, 2], ...
    'XTickLabel', {'Before', 'After'});

ylabel(ax4, 'Pose loss');

lossReduction = 100 * ...
    (rawLoss - refinedLoss) / rawLoss;

title(ax4, sprintf( ...
    '(d) Pose refinement (%.1f%% reduction)', ...
    lossReduction));

ylim(ax4, [0, max(values) * 1.25]);

hold(ax4, 'on');

for k = 1:2

    text(ax4, k, ...
        values(k) + max(values) * 0.04, ...
        sprintf('%.3f', values(k)), ...
        'HorizontalAlignment', 'center', ...
        'FontSize', 9, ...
        'Color', 'black');

end

grid(ax4, 'on');

%% Print example results

fprintf('\n========== RANSAC Example ==========\n');

fprintf('Sequence: %d\n', scene.sequence);
fprintf('Frame: %d\n', scene.frameIdx);

fprintf('True inliers: %d\n', sum(trueInliers));
fprintf('Estimated inliers: %d\n', ...
    sum(predictedInliers));

fprintf('Refined inliers: %d\n', ...
    sum(refinedInliers));

fprintf('Classification accuracy: %.2f%%\n', ...
    classificationAccuracy);

fprintf('\nBefore refinement:\n');
fprintf('Rotation error: %.6f deg\n', rawRot);
fprintf('Translation error: %.6f cm\n', ...
    100 * rawTrans);
fprintf('Pose loss: %.6f\n', rawLoss);

fprintf('\nAfter refinement:\n');
fprintf('Rotation error: %.6f deg\n', refinedRot);
fprintf('Translation error: %.6f cm\n', ...
    100 * refinedTrans);
fprintf('Pose loss: %.6f\n', refinedLoss);

fprintf('Pose loss reduction: %.2f%%\n', ...
    100 * (rawLoss - refinedLoss) / rawLoss);

%% Export

exportPaperFigure(fig, outputDir, ...
    'fig02_classical_ransac');