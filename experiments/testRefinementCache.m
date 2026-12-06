clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

%% Load Office validation dataset

data = load(fullfile( ...
    projectRoot, 'data', 'processed', ...
    'office', 'valDataset.mat'));

% Start with only two scenes
dataset = data.valDataset(1:2);

%% Precompute refinement

[dataset, stats] = cacheRefinedHypotheses( ...
    dataset, cfg, cfg.seed + 3000);

%% Collect statistics

originalLosses = [];
refinedLosses = [];

originalSuccess = false(1, 0);
refinedSuccess = false(1, 0);
refinementApplied = false(1, 0);

for i = 1:numel(dataset)

    originalLosses = [
        originalLosses, dataset(i).poseLosses
    ];

    refinedLosses = [
        refinedLosses, dataset(i).refinedPoseLosses
    ];

    originalSuccess = [
        originalSuccess, ...
        dataset(i).successfulHypotheses
    ];

    refinedSuccess = [
        refinedSuccess, ...
        dataset(i).refinedSuccessfulHypotheses
    ];

    refinementApplied = [
        refinementApplied, ...
        dataset(i).refinementApplied
    ];

end

%% Compare all hypotheses

fprintf('\n========== Before vs After Refinement ==========\n');

fprintf('Original mean loss: %.4f\n', ...
    mean(originalLosses));

fprintf('Refined mean loss: %.4f\n', ...
    mean(refinedLosses));

fprintf('Original success: %.2f%%\n', ...
    100 * mean(originalSuccess));

fprintf('Refined success: %.2f%%\n', ...
    100 * mean(refinedSuccess));

%% Compare only hypotheses that underwent refinement

idx = logical(refinementApplied);

if any(idx)

    fprintf('\n========== Refined Subset ==========\n');

    fprintf('Original mean loss: %.4f\n', ...
        mean(originalLosses(idx)));

    fprintf('Refined mean loss: %.4f\n', ...
        mean(refinedLosses(idx)));

    fprintf('Original success: %.2f%%\n', ...
        100 * mean(originalSuccess(idx)));

    fprintf('Refined success: %.2f%%\n', ...
        100 * mean(refinedSuccess(idx)));

    fprintf('Hypotheses improved: %.2f%%\n', ...
        100 * mean(refinedLosses(idx) < ...
                   originalLosses(idx)));

end

%% Runtime estimate

secondsPerScene = stats.elapsedTime / numel(dataset);

fprintf('\n========== Estimated Runtime ==========\n');

fprintf('Seconds per scene: %.2f\n', secondsPerScene);

fprintf('Training cache (100 scenes): %.2f minutes\n', ...
    secondsPerScene * cfg.officeNumTrainFrames / 60);

fprintf('Validation cache (20 scenes): %.2f minutes\n', ...
    secondsPerScene * cfg.officeNumValFrames / 60);

fprintf('Testing cache (50 scenes): %.2f minutes\n', ...
    secondsPerScene * cfg.officeNumTestFrames / 60);

%% Visualization

figure('Name', 'Hypothesis Refinement', 'Color', 'w');

subplot(1, 2, 1);

scatter(originalLosses(idx), ...
        refinedLosses(idx), 15, 'filled');

hold on;

if any(idx)

    maxLoss = max([
        originalLosses(idx), refinedLosses(idx)
    ]);

    plot([0, maxLoss], [0, maxLoss], '--k');

end

xlabel('Original pose loss');
ylabel('Refined pose loss');

title('Individual Hypothesis Improvement');
grid on;
axis equal;

subplot(1, 2, 2);

bar(100 * [
    mean(originalSuccess)
    mean(refinedSuccess)
]);

xticklabels({'Before', 'After'});
ylabel('Successful hypotheses (%)');

title('Effect of Refinement');
ylim([0, 105]);
grid on;

%% Save smoke test results

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

save(fullfile(outputDir, 'refinement_smoke_test.mat'), ...
    'dataset', 'stats', ...
    'originalLosses', 'refinedLosses', ...
    'originalSuccess', 'refinedSuccess', ...
    'refinementApplied', 'cfg', '-v7.3');

fprintf('\nRefinement smoke test complete.\n');