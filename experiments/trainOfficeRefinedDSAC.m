clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

rng(cfg.seed);

%% Paths

datasetDir = fullfile( ...
    projectRoot, 'data', 'processed', ...
    'office', 'refined');

checkpointDir = fullfile( ...
    projectRoot, 'results', ...
    'checkpoints', 'office');

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

%% Load refinement caches

trainData = load(fullfile( ...
    datasetDir, 'trainDataset.mat'));

valData = load(fullfile( ...
    datasetDir, 'valDataset.mat'));

trainDataset = trainData.trainDataset;
valDataset = valData.valDataset;

fprintf('\n========== Refinement-Aware DSAC ==========\n');

fprintf('Training scenes: %d\n', ...
    numel(trainDataset));

fprintf('Validation scenes: %d\n', ...
    numel(valDataset));

%% Create refinement-aware dataset views

refinedTrainDataset = ...
    useRefinedTargets(trainDataset);

refinedValDataset = ...
    useRefinedTargets(valDataset);

%% Load existing checkpoints

componentwise = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

originalDSAC = load(fullfile( ...
    checkpointDir, 'dsac_best.mat'));

net = componentwise.net;

fprintf('Office componentwise checkpoint loaded.\n');

%% Evaluate componentwise model before training

beforeMetrics = evaluateDSAC( ...
    net, refinedValDataset, cfg);

fprintf('\n========== Before Fine-Tuning ==========\n');

fprintf('Expected refined pose loss: %.4f\n', ...
    beforeMetrics.meanExpectedLoss);

fprintf('Entropy: %.4f\n', ...
    beforeMetrics.meanEntropy);

fprintf('Expected localization success: %.2f%%\n', ...
    100 * beforeMetrics.meanExpectedSuccess);

%% Train refinement-aware DSAC

rng(cfg.seed);

[net, history] = trainDSACNetwork( ...
    net, ...
    refinedTrainDataset, ...
    refinedValDataset, ...
    cfg);

%% Save separate checkpoint

checkpointPath = fullfile( ...
    checkpointDir, 'dsac_refined_best.mat');

save(checkpointPath, ...
    'net', 'history', 'cfg', '-v7.3');

fprintf('\nCheckpoint saved to:\n%s\n', ...
    checkpointPath);

%% Evaluate all models on original hypotheses

componentwiseRaw = evaluateDSAC( ...
    componentwise.net, valDataset, cfg);

originalDSACRaw = evaluateDSAC( ...
    originalDSAC.net, valDataset, cfg);

refinedDSACRaw = evaluateDSAC( ...
    net, valDataset, cfg);

%% Evaluate all models after refinement

componentwiseRefined = evaluateDSAC( ...
    componentwise.net, refinedValDataset, cfg);

originalDSACRefined = evaluateDSAC( ...
    originalDSAC.net, refinedValDataset, cfg);

refinedDSACRefined = evaluateDSAC( ...
    net, refinedValDataset, cfg);

%% Compare DSAC training objectives

methodNames = {
    'Componentwise'
    'Original DSAC'
    'Refinement-Aware DSAC'
};

entropy = [
    componentwiseRaw.meanEntropy
    originalDSACRaw.meanEntropy
    refinedDSACRaw.meanEntropy
];

rawLoss = [
    componentwiseRaw.meanExpectedLoss
    originalDSACRaw.meanExpectedLoss
    refinedDSACRaw.meanExpectedLoss
];

refinedLoss = [
    componentwiseRefined.meanExpectedLoss
    originalDSACRefined.meanExpectedLoss
    refinedDSACRefined.meanExpectedLoss
];

rawSuccess = 100 * [
    componentwiseRaw.meanExpectedSuccess
    originalDSACRaw.meanExpectedSuccess
    refinedDSACRaw.meanExpectedSuccess
];

refinedSuccess = 100 * [
    componentwiseRefined.meanExpectedSuccess
    originalDSACRefined.meanExpectedSuccess
    refinedDSACRefined.meanExpectedSuccess
];

comparisonTable = table( ...
    methodNames, ...
    entropy, ...
    rawLoss, ...
    refinedLoss, ...
    rawSuccess, ...
    refinedSuccess, ...
    'VariableNames', {
        'Method'
        'Entropy'
        'RawExpectedLoss'
        'RefinedExpectedLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
    });

fprintf('\n========== DSAC Objective Comparison ==========\n');

disp(comparisonTable);

%% Classical RANSAC comparison

baselineNames = {
    'Classical RANSAC'
    'Classical RANSAC + Refinement'
    'Componentwise Sampling + Refinement'
    'Original DSAC + Refinement'
    'Refinement-Aware DSAC + Refinement'
    'Original DSAC Argmax + Refinement'
    'Refinement-Aware DSAC Argmax + Refinement'
    'Refined Oracle Selection'
};

baselineLosses = [
    componentwiseRaw.meanRansacLoss
    componentwiseRefined.meanRansacLoss
    componentwiseRefined.meanExpectedLoss
    originalDSACRefined.meanExpectedLoss
    refinedDSACRefined.meanExpectedLoss
    originalDSACRefined.meanSelectedLoss
    refinedDSACRefined.meanSelectedLoss
    refinedDSACRefined.meanOracleLoss
];

baselineSuccess = 100 * [
    componentwiseRaw.ransacSuccessRate
    componentwiseRefined.ransacSuccessRate
    componentwiseRefined.meanExpectedSuccess
    originalDSACRefined.meanExpectedSuccess
    refinedDSACRefined.meanExpectedSuccess
    originalDSACRefined.selectedSuccessRate
    refinedDSACRefined.selectedSuccessRate
    mean(arrayfun(@(s) ...
        any(s.refinedSuccessfulHypotheses), ...
        valDataset))
];

baselineTable = table( ...
    baselineNames, ...
    baselineLosses, ...
    baselineSuccess, ...
    'VariableNames', {
        'Method'
        'MeanPoseLoss'
        'SuccessPercent'
    });

fprintf('\n========== Refined Baseline Comparison ==========\n');

disp(baselineTable);

%% Entropy investigation

entropyChange = ...
    refinedDSACRaw.meanEntropy - ...
    originalDSACRaw.meanEntropy;

fprintf('\n========== Entropy Investigation ==========\n');

fprintf('Componentwise entropy: %.4f\n', ...
    componentwiseRaw.meanEntropy);

fprintf('Original DSAC entropy: %.4f\n', ...
    originalDSACRaw.meanEntropy);

fprintf('Refinement-aware DSAC entropy: %.4f\n', ...
    refinedDSACRaw.meanEntropy);

fprintf('Entropy change from refinement-aware training: %.4f\n', ...
    entropyChange);

fprintf('Original DSAC effective hypotheses: %.2f\n', ...
    exp(originalDSACRaw.meanEntropy));

fprintf('Refinement-aware effective hypotheses: %.2f\n', ...
    exp(refinedDSACRaw.meanEntropy));

%% Verify entropy consistency

% Refinement changes the losses, not the score distribution.

assert(abs(componentwiseRaw.meanEntropy - ...
           componentwiseRefined.meanEntropy) < 1e-6);

assert(abs(originalDSACRaw.meanEntropy - ...
           originalDSACRefined.meanEntropy) < 1e-6);

assert(abs(refinedDSACRaw.meanEntropy - ...
           refinedDSACRefined.meanEntropy) < 1e-6);

fprintf('Entropy consistency checks passed.\n');

%% Load SoftAM validation entropy

softamData = load(fullfile( ...
    outputDir, 'softam_validation.mat'));

softamEntropy = ...
    softamData.afterMetrics.meanEntropy;

%% Updated preliminary Figure 3(b)

entropyNames = {
    'Componentwise'
    'SoftAM'
    'DSAC'
};

paperEntropy = [
    2.77
    1.95
    3.87
];

originalEntropy = [
    componentwiseRaw.meanEntropy
    softamEntropy
    originalDSACRaw.meanEntropy
];

refinementAwareEntropy = [
    componentwiseRaw.meanEntropy
    softamEntropy
    refinedDSACRaw.meanEntropy
];

entropyTable = table( ...
    entropyNames, ...
    paperEntropy, ...
    originalEntropy, ...
    refinementAwareEntropy, ...
    'VariableNames', {
        'Method'
        'OriginalPaper'
        'OriginalImplementation'
        'RefinementAwareDSAC'
    });

fprintf('\n========== Updated Figure 3(b) Comparison ==========\n');

disp(entropyTable);

%% Plot training convergence

figure('Name', ...
    'Refinement-Aware DSAC Training', ...
    'Color', 'w');

subplot(1, 3, 1);

plot(history.trainLoss, ...
    'LineWidth', 1.5);

hold on;

plot(history.valLoss, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Expected refined pose loss');

legend('Train', 'Validation');

title('Training Convergence');
grid on;

subplot(1, 3, 2);

plot(history.trainEntropy, ...
    'LineWidth', 1.5);

hold on;

plot(history.valEntropy, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Entropy (nats)');

legend('Train', 'Validation');

title('Entropy');
grid on;

subplot(1, 3, 3);

plot(100 * history.valExpectedSuccess, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Expected success (%)');

title('Localization Success');

ylim([0, 105]);
grid on;

%% Plot objective ablation

figure('Name', ...
    'DSAC Refinement Ablation', ...
    'Color', 'w');

subplot(1, 3, 1);

bar(entropy);

xticklabels(methodNames);
xtickangle(25);

ylabel('Entropy (nats)');
title('Selection Entropy');

ylim([0, log(cfg.numHypotheses) + 0.5]);
grid on;

subplot(1, 3, 2);

bar([rawLoss, refinedLoss]);

xticklabels(methodNames);
xtickangle(25);

ylabel('Expected pose loss');

legend('Before refinement', ...
       'After refinement');

title('Pose Accuracy');
grid on;

subplot(1, 3, 3);

bar([rawSuccess, refinedSuccess]);

xticklabels(methodNames);
xtickangle(25);

ylabel('Expected success (%)');

legend('Before refinement', ...
       'After refinement');

title('Localization Success');

ylim([0, 105]);
grid on;

%% Updated Figure 3(b) comparison

figure('Name', ...
    'Preliminary Figure 3b Comparison', ...
    'Color', 'w');

bar([
    paperEntropy, ...
    originalEntropy, ...
    refinementAwareEntropy
]);

xticklabels(entropyNames);

ylabel('Mean entropy (nats)');

legend( ...
    'Original Paper (Test)', ...
    'Our Original Models (Val)', ...
    'Our Refined DSAC (Val)', ...
    'Location', 'best');

hold on;

yline(log(cfg.numHypotheses), ...
    '--k', 'Maximum entropy');

title('Hypothesis Selection Entropy');

ylim([0, 6]);
grid on;

%% Save results

save(fullfile(outputDir, ...
    'dsac_refined_validation.mat'), ...
    'componentwiseRaw', ...
    'originalDSACRaw', ...
    'refinedDSACRaw', ...
    'componentwiseRefined', ...
    'originalDSACRefined', ...
    'refinedDSACRefined', ...
    'beforeMetrics', ...
    'comparisonTable', ...
    'baselineTable', ...
    'entropyTable', ...
    'entropyChange', ...
    'history', ...
    'cfg', '-v7.3');

fprintf('\nRefinement-aware DSAC experiment complete.\n');