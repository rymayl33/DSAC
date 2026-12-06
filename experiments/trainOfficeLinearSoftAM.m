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
    projectRoot, 'data', 'processed', 'office');

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', ...
    'office', 'linear_targets');

outputDir = fullfile( ...
    projectRoot, 'results', ...
    'office', 'linear_targets');

if ~exist(checkpointDir, 'dir')
    mkdir(checkpointDir);
end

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

fprintf('\n========== Office SoftAM Training ==========\n');

fprintf('Training scenes: %d\n', numel(trainDataset));
fprintf('Validation scenes: %d\n', numel(valDataset));

%% Load Office componentwise checkpoint

checkpoint = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

net = checkpoint.net;

fprintf('Office componentwise checkpoint loaded.\n');

%% Evaluate before fine-tuning

beforeMetrics = evaluateSoftAM( ...
    net, valDataset, cfg);

fprintf('\n========== Before SoftAM Fine-Tuning ==========\n');

fprintf('Mean pose loss: %.4f\n', ...
    beforeMetrics.meanPoseLoss);

fprintf('Mean rotation error: %.4f degrees\n', ...
    beforeMetrics.meanRotationError);

fprintf('Mean translation error: %.4f cm\n', ...
    100 * beforeMetrics.meanTranslationError);

fprintf('Mean entropy: %.4f\n', ...
    beforeMetrics.meanEntropy);

fprintf('Localization success: %.2f%%\n', ...
    100 * beforeMetrics.successRate);

%% SoftAM fine-tuning

[net, history] = trainSoftAMNetwork( ...
    net, trainDataset, valDataset, cfg);

%% Save checkpoint

checkpointPath = fullfile( ...
    checkpointDir, 'softam_best.mat');

save(checkpointPath, ...
    'net', 'history', 'cfg', '-v7.3');

fprintf('\nCheckpoint saved to:\n%s\n', checkpointPath);

%% Evaluate after fine-tuning

afterMetrics = evaluateSoftAM( ...
    net, valDataset, cfg);

fprintf('\n========== Office SoftAM Validation ==========\n');

fprintf('Best epoch: %d\n', history.bestEpoch);

fprintf('Best validation pose loss: %.6f\n', ...
    history.bestValLoss);

fprintf('Training time: %.2f seconds\n', ...
    history.trainingTime);

fprintf('Mean pose loss: %.4f\n', ...
    afterMetrics.meanPoseLoss);

fprintf('Mean rotation error: %.4f degrees\n', ...
    afterMetrics.meanRotationError);

fprintf('Mean translation error: %.4f cm\n', ...
    100 * afterMetrics.meanTranslationError);

fprintf('Mean entropy: %.4f\n', ...
    afterMetrics.meanEntropy);

fprintf('Localization success: %.2f%%\n', ...
    100 * afterMetrics.successRate);

%% Fine-tuning improvement

lossReduction = 100 * ...
    (beforeMetrics.meanPoseLoss - ...
     afterMetrics.meanPoseLoss) / ...
    max(beforeMetrics.meanPoseLoss, eps);

successImprovement = 100 * ...
    (afterMetrics.successRate - ...
     beforeMetrics.successRate);

fprintf('\n========== SoftAM Improvement ==========\n');

fprintf('Pose loss reduction: %.2f%%\n', ...
    lossReduction);

fprintf('Success improvement: %.2f pp\n', ...
    successImprovement);

%% Plot training history

figure('Name', 'Office SoftAM Training', ...
    'Color', 'w');

subplot(1, 3, 1);

plot(history.trainLoss, 'LineWidth', 1.5);
hold on;
plot(history.valLoss, 'LineWidth', 1.5);

xline(history.bestEpoch, '--k', 'Best epoch');

xlabel('Epoch');
ylabel('Pose loss');

legend('Training', 'Validation', ...
    'Location', 'best');

title('SoftAM Loss');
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

plot(100 * history.valSuccess, ...
    'LineWidth', 1.5);

xlabel('Epoch');
ylabel('Success (%)');

ylim([0, 105]);

title('Validation Success');
grid on;

sgtitle('Office SoftAM Fine-Tuning');

%% Save results

save(fullfile(outputDir, 'softam_validation.mat'), ...
    'beforeMetrics', ...
    'afterMetrics', ...
    'history', ...
    'lossReduction', ...
    'successImprovement', ...
    'cfg', '-v7.3');

fprintf('\nOffice SoftAM training complete.\n');