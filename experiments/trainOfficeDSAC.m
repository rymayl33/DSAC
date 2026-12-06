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
    projectRoot, 'data', 'processed', 'office');

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', 'office');

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

%% Load Office datasets

trainData = load(fullfile( ...
    datasetDir, 'trainDataset.mat'));

valData = load(fullfile( ...
    datasetDir, 'valDataset.mat'));

trainDataset = trainData.trainDataset;
valDataset = valData.valDataset;

fprintf('\n========== Office DSAC Training ==========\n');

fprintf('Training scenes: %d\n', numel(trainDataset));
fprintf('Validation scenes: %d\n', numel(valDataset));

%% Load Office componentwise checkpoint

checkpoint = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

net = checkpoint.net;

fprintf('Office componentwise checkpoint loaded.\n');

%% Evaluate before fine-tuning

beforeMetrics = evaluateDSAC( ...
    net, valDataset, cfg);

fprintf('\n========== Before DSAC Fine-Tuning ==========\n');

fprintf('Mean expected pose loss: %.4f\n', ...
    beforeMetrics.meanExpectedLoss);

fprintf('Mean entropy: %.4f\n', ...
    beforeMetrics.meanEntropy);

fprintf('Expected sampling success: %.2f%%\n', ...
    100 * beforeMetrics.meanExpectedSuccess);

fprintf('Argmax pose loss: %.4f\n', ...
    beforeMetrics.meanSelectedLoss);

fprintf('Argmax success: %.2f%%\n', ...
    100 * beforeMetrics.selectedSuccessRate);

%% DSAC fine-tuning

[net, history] = trainDSACNetwork( ...
    net, trainDataset, valDataset, cfg);

%% Save checkpoint

checkpointPath = fullfile( ...
    checkpointDir, 'dsac_best.mat');

save(checkpointPath, ...
    'net', 'history', 'cfg', '-v7.3');

fprintf('\nCheckpoint saved to:\n%s\n', checkpointPath);

%% Evaluate after fine-tuning

afterMetrics = evaluateDSAC( ...
    net, valDataset, cfg);

fprintf('\n========== Office DSAC Validation ==========\n');

fprintf('Best epoch: %d\n', history.bestEpoch);

fprintf('Best validation expected loss: %.6f\n', ...
    history.bestValLoss);

fprintf('Training time: %.2f seconds\n', ...
    history.trainingTime);

fprintf('Mean expected pose loss: %.4f\n', ...
    afterMetrics.meanExpectedLoss);

fprintf('Mean entropy: %.4f\n', ...
    afterMetrics.meanEntropy);

fprintf('Expected sampling success: %.2f%%\n', ...
    100 * afterMetrics.meanExpectedSuccess);

fprintf('Argmax pose loss: %.4f\n', ...
    afterMetrics.meanSelectedLoss);

fprintf('Argmax success: %.2f%%\n', ...
    100 * afterMetrics.selectedSuccessRate);

%% Fine-tuning improvement

lossReduction = 100 * ...
    (beforeMetrics.meanExpectedLoss - ...
     afterMetrics.meanExpectedLoss) / ...
    max(beforeMetrics.meanExpectedLoss, eps);

successImprovement = 100 * ...
    (afterMetrics.meanExpectedSuccess - ...
     beforeMetrics.meanExpectedSuccess);

fprintf('\n========== Fine-Tuning Improvement ==========\n');

fprintf('Expected pose loss reduction: %.2f%%\n', ...
    lossReduction);

fprintf('Sampling success improvement: %.2f pp\n', ...
    successImprovement);

%% Compare all current Office methods

methodNames = {
    'Uniform Random'
    'Classical RANSAC'
    'Componentwise Argmax'
    'Componentwise Sampling'
    'DSAC Sampling'
    'DSAC Argmax'
    'Oracle Selection'
};

meanLosses = [
    afterMetrics.meanUniformLoss
    afterMetrics.meanRansacLoss
    beforeMetrics.meanSelectedLoss
    beforeMetrics.meanExpectedLoss
    afterMetrics.meanExpectedLoss
    afterMetrics.meanSelectedLoss
    afterMetrics.meanOracleLoss
];

numScenes = numel(valDataset);

uniformSuccess = zeros(numScenes, 1);
oracleSuccess = zeros(numScenes, 1);

for i = 1:numScenes

    uniformSuccess(i) = mean( ...
        valDataset(i).successfulHypotheses);

    oracleSuccess(i) = any( ...
        valDataset(i).successfulHypotheses);

end

successRates = 100 * [
    mean(uniformSuccess)
    afterMetrics.ransacSuccessRate
    beforeMetrics.selectedSuccessRate
    beforeMetrics.meanExpectedSuccess
    afterMetrics.meanExpectedSuccess
    afterMetrics.selectedSuccessRate
    mean(oracleSuccess)
];

resultsTable = table( ...
    methodNames, ...
    meanLosses, ...
    successRates, ...
    'VariableNames', { ...
        'Method', ...
        'MeanPoseLoss', ...
        'SuccessPercent'});

fprintf('\n========== Office Method Comparison ==========\n');

disp(resultsTable);

%% Plot training history

figure('Name', 'Office DSAC Training', ...
    'Color', 'w');

subplot(1, 3, 1);

plot(history.trainLoss, 'LineWidth', 1.5);
hold on;
plot(history.valLoss, 'LineWidth', 1.5);

xline(history.bestEpoch, '--k', 'Best epoch');

xlabel('Epoch');
ylabel('Expected pose loss');

legend('Training', 'Validation', ...
    'Location', 'best');

title('DSAC Loss');
grid on;

subplot(1, 3, 2);

plot(history.trainEntropy, 'LineWidth', 1.5);
hold on;
plot(history.valEntropy, 'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Entropy (nats)');

legend('Training', 'Validation', ...
    'Location', 'best');

title('Hypothesis Entropy');
grid on;

subplot(1, 3, 3);

plot(100 * history.valExpectedSuccess, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Expected success (%)');

ylim([0, 105]);

title('Validation Localization Success');
grid on;

sgtitle('Office DSAC Fine-Tuning');

%% Plot before and after comparison

figure('Name', 'Office DSAC Improvement', ...
    'Color', 'w');

subplot(1, 3, 1);

bar([
    beforeMetrics.meanExpectedLoss
    afterMetrics.meanExpectedLoss
]);

xticklabels({'Componentwise', 'DSAC'});
ylabel('Expected pose loss');
title('Pose Loss');
grid on;

subplot(1, 3, 2);

bar(100 * [
    beforeMetrics.meanExpectedSuccess
    afterMetrics.meanExpectedSuccess
]);

xticklabels({'Componentwise', 'DSAC'});
ylabel('Success (%)');
ylim([0, 105]);

title('Sampling Success');
grid on;

subplot(1, 3, 3);

bar([
    beforeMetrics.meanEntropy
    afterMetrics.meanEntropy
]);

xticklabels({'Componentwise', 'DSAC'});
ylabel('Entropy (nats)');

title('Hypothesis Entropy');
grid on;

sgtitle('Effect of Office DSAC Fine-Tuning');

%% Save results

save(fullfile(outputDir, 'dsac_validation.mat'), ...
    'beforeMetrics', ...
    'afterMetrics', ...
    'history', ...
    'resultsTable', ...
    'lossReduction', ...
    'successImprovement', ...
    'cfg', '-v7.3');

fprintf('\nOffice DSAC training complete.\n');