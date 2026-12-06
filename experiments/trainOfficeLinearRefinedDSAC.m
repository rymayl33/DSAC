clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

cfg.scoreTargetMode = 'linear';
cfg.scoreBeta = 10.0;

rng(cfg.seed);

%% Paths

datasetDir = fullfile( ...
    projectRoot, 'data', 'processed', ...
    'office', 'refined');

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', ...
    'office', 'linear_targets');

outputDir = fullfile( ...
    projectRoot, 'results', ...
    'office', 'linear_targets');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

%% Load datasets

trainData = load(fullfile( ...
    datasetDir, 'trainDataset.mat'));

valData = load(fullfile( ...
    datasetDir, 'valDataset.mat'));

trainDataset = trainData.trainDataset;
valDataset = valData.valDataset;

refinedTrainDataset = ...
    useRefinedTargets(trainDataset);

refinedValDataset = ...
    useRefinedTargets(valDataset);

%% Load linear-target componentwise checkpoint

componentwise = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

net = componentwise.net;

fprintf('\n========== Linear-Target Refined DSAC ==========\n');

%% Evaluate before training

beforeRaw = evaluateDSAC( ...
    net, valDataset, cfg);

beforeRefined = evaluateDSAC( ...
    net, refinedValDataset, cfg);

fprintf('Initial entropy: %.4f\n', ...
    beforeRaw.meanEntropy);

fprintf('Initial expected refined loss: %.4f\n', ...
    beforeRefined.meanExpectedLoss);

fprintf('Initial refined success: %.2f%%\n', ...
    100 * beforeRefined.meanExpectedSuccess);

%% Train DSAC

rng(cfg.seed);

[net, history] = trainDSACNetwork( ...
    net, ...
    refinedTrainDataset, ...
    refinedValDataset, ...
    cfg);

%% Save checkpoint

save(fullfile(checkpointDir, ...
    'dsac_refined_best.mat'), ...
    'net', 'history', 'cfg', '-v7.3');

%% Evaluate after training

afterRaw = evaluateDSAC( ...
    net, valDataset, cfg);

afterRefined = evaluateDSAC( ...
    net, refinedValDataset, cfg);

%% Compare with logarithmic-target DSAC

logData = load(fullfile( ...
    projectRoot, 'results', 'office', ...
    'dsac_refined_validation.mat'));

logRaw = logData.refinedDSACRaw;
logRefined = logData.refinedDSACRefined;

%% Results

methodNames = {
    'Linear Componentwise'
    'Linear Refined DSAC'
    'Log Refined DSAC'
};

entropy = [
    beforeRaw.meanEntropy
    afterRaw.meanEntropy
    logRaw.meanEntropy
];

rawLoss = [
    beforeRaw.meanExpectedLoss
    afterRaw.meanExpectedLoss
    logRaw.meanExpectedLoss
];

refinedLoss = [
    beforeRefined.meanExpectedLoss
    afterRefined.meanExpectedLoss
    logRefined.meanExpectedLoss
];

rawSuccess = 100 * [
    beforeRaw.meanExpectedSuccess
    afterRaw.meanExpectedSuccess
    logRaw.meanExpectedSuccess
];

refinedSuccess = 100 * [
    beforeRefined.meanExpectedSuccess
    afterRefined.meanExpectedSuccess
    logRefined.meanExpectedSuccess
];

comparisonTable = table( ...
    methodNames, entropy, rawLoss, ...
    refinedLoss, rawSuccess, refinedSuccess, ...
    'VariableNames', {
        'Method'
        'Entropy'
        'RawExpectedLoss'
        'RefinedExpectedLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
    });

fprintf('\n========== Score Target Comparison ==========\n');

disp(comparisonTable);

fprintf('Entropy change after DSAC training: %.4f\n', ...
    afterRaw.meanEntropy - beforeRaw.meanEntropy);

%% Plot training

figure('Color', 'w', ...
    'Name', 'Linear-Target DSAC Training');

subplot(1, 3, 1);

plot(history.trainLoss, 'LineWidth', 1.5);
hold on;
plot(history.valLoss, 'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Expected refined pose loss');
legend('Train', 'Validation');
title('Training Convergence');
grid on;

subplot(1, 3, 2);

plot(history.trainEntropy, 'LineWidth', 1.5);
hold on;
plot(history.valEntropy, 'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Entropy (nats)');
legend('Train', 'Validation');
title('Selection Entropy');
grid on;

subplot(1, 3, 3);

plot(100 * history.valExpectedSuccess, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Expected success (%)');
title('Localization Success');
ylim([0, 105]);
grid on;

%% Save results

save(fullfile(outputDir, ...
    'dsac_refined_validation.mat'), ...
    'beforeRaw', ...
    'beforeRefined', ...
    'afterRaw', ...
    'afterRefined', ...
    'comparisonTable', ...
    'history', ...
    'cfg', '-v7.3');

fprintf('\nLinear-target refined DSAC complete.\n');