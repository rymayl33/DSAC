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
    projectRoot, 'results', ...
    'checkpoints', 'office', 'linear_targets');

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

fprintf('\n========== Office Componentwise Training ==========\n');

fprintf('Training scenes: %d\n', numel(trainDataset));
fprintf('Validation scenes: %d\n', numel(valDataset));

%% Prepare scoring data

fprintf('\nPreparing training data...\n');

[XTrain, YTrain] = prepareScoringData( ...
    trainDataset, cfg);

fprintf('\nPreparing validation data...\n');

[XVal, YVal] = prepareScoringData( ...
    valDataset, cfg);

%% Initialize a new scoring network

net = createScoringNetwork(cfg);

fprintf('\nNew scoring network initialized.\n');

%% Componentwise pretraining

[net, history] = pretrainScoringNetwork( ...
    net, ...
    XTrain, YTrain, ...
    XVal, YVal, ...
    cfg);

%% Save best checkpoint

checkpointPath = fullfile( ...
    checkpointDir, 'componentwise_best.mat');

save(checkpointPath, ...
    'net', 'history', 'cfg', '-v7.3');

fprintf('\nCheckpoint saved to:\n%s\n', checkpointPath);

%% Evaluate Office-trained network

metrics = evaluateDSAC(net, valDataset, cfg);

fprintf('\n========== Office Componentwise Validation ==========\n');

fprintf('Best epoch: %d\n', history.bestEpoch);

fprintf('Best validation MAE: %.6f\n', ...
    history.bestValLoss);

fprintf('Training time: %.2f seconds\n', ...
    history.trainingTime);

fprintf('Mean entropy: %.4f\n', ...
    metrics.meanEntropy);

fprintf('Maximum entropy: %.4f\n', ...
    log(cfg.numHypotheses));

fprintf('Mean expected pose loss: %.4f\n', ...
    metrics.meanExpectedLoss);

fprintf('Expected sampling success: %.2f%%\n', ...
    100 * metrics.meanExpectedSuccess);

fprintf('Mean selected pose loss: %.4f\n', ...
    metrics.meanSelectedLoss);

fprintf('Argmax success rate: %.2f%%\n', ...
    100 * metrics.selectedSuccessRate);

fprintf('Classical RANSAC pose loss: %.4f\n', ...
    metrics.meanRansacLoss);

fprintf('Classical RANSAC success: %.2f%%\n', ...
    100 * metrics.ransacSuccessRate);

fprintf('Oracle pose loss: %.4f\n', ...
    metrics.meanOracleLoss);

%% Plot training curves

figure('Name', 'Office Componentwise Training', ...
    'Color', 'w');

plot(history.trainLoss, ...
    'LineWidth', 1.5);

hold on;

plot(history.valLoss, ...
    'LineWidth', 1.5);

xline(history.bestEpoch, ...
    '--k', 'Best epoch');

xlabel('Epoch');
ylabel('Mean absolute error');

legend('Training', 'Validation', ...
    'Location', 'best');

title('Office Componentwise Score Pretraining');

grid on;

%% Save results

save(fullfile(outputDir, ...
    'componentwise_validation.mat'), ...
    'metrics', ...
    'history', ...
    'cfg', '-v7.3');

fprintf('\nOffice componentwise training complete.\n');