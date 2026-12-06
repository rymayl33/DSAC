clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

%% Paths

datasetDir = fullfile( ...
    projectRoot, 'data', 'processed', 'office');

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', 'office');

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

%% Load validation data

data = load(fullfile(datasetDir, 'valDataset.mat'));

valDataset = data.valDataset;

%% Load both SoftAM checkpoints

logModel = load(fullfile( ...
    checkpointDir, 'softam_best.mat'));

linearModel = load(fullfile( ...
    checkpointDir, 'linear_targets', ...
    'softam_best.mat'));

%% Evaluate SoftAM with refinement

fprintf('\n========== Log-Target SoftAM ==========\n');

logMetrics = evaluateRefinedSoftAM( ...
    logModel.net, valDataset, cfg);

fprintf('Raw pose loss: %.4f\n', ...
    logMetrics.meanRawLoss);

fprintf('Refined pose loss: %.4f\n', ...
    logMetrics.meanRefinedLoss);

fprintf('Refined success: %.2f%%\n', ...
    100 * logMetrics.refinedSuccessRate);

fprintf('Refined scenes: %d/%d\n', ...
    logMetrics.numRefined, numel(valDataset));

fprintf('\n========== Linear-Target SoftAM ==========\n');

linearMetrics = evaluateRefinedSoftAM( ...
    linearModel.net, valDataset, cfg);

fprintf('Raw pose loss: %.4f\n', ...
    linearMetrics.meanRawLoss);

fprintf('Refined pose loss: %.4f\n', ...
    linearMetrics.meanRefinedLoss);

fprintf('Refined success: %.2f%%\n', ...
    100 * linearMetrics.refinedSuccessRate);

fprintf('Refined scenes: %d/%d\n', ...
    linearMetrics.numRefined, numel(valDataset));

%% Load previous DSAC results

logDSAC = load(fullfile( ...
    outputDir, 'dsac_refined_validation.mat'));

linearDSAC = load(fullfile( ...
    outputDir, 'linear_targets', ...
    'dsac_refined_validation.mat'));

%% Complete baseline comparison

methodNames = {
    'Classical RANSAC'
    'Log Componentwise Sampling'
    'Log DSAC (Unrefined Training)'
    'Log DSAC (Refined Training)'
    'Linear Componentwise Sampling'
    'Linear DSAC (Refined Training)'
    'Log SoftAM'
    'Linear SoftAM'
};

rawLoss = [
    logDSAC.componentwiseRaw.meanRansacLoss
    logDSAC.componentwiseRaw.meanExpectedLoss
    logDSAC.originalDSACRaw.meanExpectedLoss
    logDSAC.refinedDSACRaw.meanExpectedLoss
    linearDSAC.beforeRaw.meanExpectedLoss
    linearDSAC.afterRaw.meanExpectedLoss
    logMetrics.meanRawLoss
    linearMetrics.meanRawLoss
];

refinedLoss = [
    logDSAC.componentwiseRefined.meanRansacLoss
    logDSAC.componentwiseRefined.meanExpectedLoss
    logDSAC.originalDSACRefined.meanExpectedLoss
    logDSAC.refinedDSACRefined.meanExpectedLoss
    linearDSAC.beforeRefined.meanExpectedLoss
    linearDSAC.afterRefined.meanExpectedLoss
    logMetrics.meanRefinedLoss
    linearMetrics.meanRefinedLoss
];

rawSuccess = 100 * [
    logDSAC.componentwiseRaw.ransacSuccessRate
    logDSAC.componentwiseRaw.meanExpectedSuccess
    logDSAC.originalDSACRaw.meanExpectedSuccess
    logDSAC.refinedDSACRaw.meanExpectedSuccess
    linearDSAC.beforeRaw.meanExpectedSuccess
    linearDSAC.afterRaw.meanExpectedSuccess
    logMetrics.rawSuccessRate
    linearMetrics.rawSuccessRate
];

refinedSuccess = 100 * [
    logDSAC.componentwiseRefined.ransacSuccessRate
    logDSAC.componentwiseRefined.meanExpectedSuccess
    logDSAC.originalDSACRefined.meanExpectedSuccess
    logDSAC.refinedDSACRefined.meanExpectedSuccess
    linearDSAC.beforeRefined.meanExpectedSuccess
    linearDSAC.afterRefined.meanExpectedSuccess
    logMetrics.refinedSuccessRate
    linearMetrics.refinedSuccessRate
];

resultsTable = table( ...
    methodNames, ...
    rawLoss, ...
    refinedLoss, ...
    rawSuccess, ...
    refinedSuccess, ...
    'VariableNames', {
        'Method'
        'RawPoseLoss'
        'RefinedPoseLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
    });

fprintf('\n========== Complete Baseline Comparison ==========\n');

disp(resultsTable);

%% Plot refined pose loss

figure('Color', 'w', ...
    'Name', 'Refined Method Comparison');

bar(refinedLoss);

xticklabels(methodNames);
xtickangle(35);

ylabel('Mean refined pose loss');
title('Localization Accuracy After Refinement');

grid on;

%% Plot success rates

figure('Color', 'w', ...
    'Name', 'Localization Success');

bar([rawSuccess, refinedSuccess]);

xticklabels(methodNames);
xtickangle(35);

ylabel('Localization success (%)');

legend('Before refinement', ...
       'After refinement', ...
       'Location', 'best');

ylim([0, 105]);
grid on;

%% Save results

save(fullfile(outputDir, ...
    'softam_refined_validation.mat'), ...
    'logMetrics', ...
    'linearMetrics', ...
    'resultsTable', ...
    'cfg', '-v7.3');

fprintf('\nRefined SoftAM evaluation complete.\n');