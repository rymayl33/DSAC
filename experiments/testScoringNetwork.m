
clear;
clc;
close all;

%% Configuration

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(genpath(projectRoot));

cfg = config();

rng(cfg.seed);

%% Load Training Dataset

datasetPath = fullfile( ...
    projectRoot, ...
    'data', ...
    'processed', 'office', ...
    'trainDataset.mat');

load(datasetPath, 'trainDataset');

%% Select First Training Scene

sample = trainDataset(1);

rawErrors = sample.reprojectionErrors;

fprintf('\n========== Raw Input ==========\n');

fprintf('Input dimensions: %d x %d\n', ...
    size(rawErrors, 1), size(rawErrors, 2));

fprintf('Nonfinite errors: %d\n', ...
    sum(~isfinite(rawErrors(:))));

%% Preprocess Reprojection Errors

features = preprocessErrors(rawErrors, cfg);

fprintf('\n========== Preprocessed Input ==========\n');

fprintf('Feature dimensions: %d x %d\n', ...
    size(features, 1), size(features, 2));

fprintf('Minimum feature value: %.4f\n', ...
    min(features(:)));

fprintf('Maximum feature value: %.4f\n', ...
    max(features(:)));

fprintf('Nonfinite features: %d\n', ...
    sum(~isfinite(features(:))));

assert(all(isfinite(features(:))), ...
    'Preprocessed features contain invalid values.');

assert(all(features(:) >= 0 & features(:) <= 1), ...
    'Features are outside the expected range.');

%% Create Network

net = createScoringNetwork(cfg);

disp(net);

%% Count Trainable Parameters

numParameters = 0;

for i = 1:height(net.Learnables)

    numParameters = numParameters + ...
        numel(net.Learnables.Value{i});

end

fprintf('\n========== Network ==========\n');

fprintf('Trainable parameters: %d\n', ...
    numParameters);

%% Forward Pass

dlX = dlarray(features, 'CB');

dlScores = predict(net, dlX);

scores = double(extractdata(dlScores));

fprintf('\n========== Forward Pass ==========\n');

fprintf('Score dimensions: %d x %d\n', ...
    size(scores, 1), size(scores, 2));

fprintf('Minimum score: %.4f\n', min(scores));
fprintf('Maximum score: %.4f\n', max(scores));

assert(all(isfinite(scores(:))), ...
    'Network produced invalid scores.');

assert(numel(scores) == sample.numHypotheses, ...
    'Incorrect number of output scores.');

%% Convert Scores to Probabilities

shiftedScores = scores - max(scores);

probabilities = exp(shiftedScores);

probabilities = probabilities / sum(probabilities);

entropy = -sum(probabilities .* ...
    log(max(probabilities, eps)));

fprintf('\n========== Probability Distribution ==========\n');

fprintf('Sum of probabilities: %.6f\n', ...
    sum(probabilities));

fprintf('Minimum probability: %.6f\n', ...
    min(probabilities));

fprintf('Maximum probability: %.6f\n', ...
    max(probabilities));

fprintf('Entropy: %.4f\n', entropy);

fprintf('Maximum possible entropy: %.4f\n', ...
    log(numel(scores)));

%% Visualize Preprocessed Features

figure;

imagesc(features);

colorbar;

xlabel('Hypothesis');
ylabel('Sorted Correspondence Error');

title('Preprocessed Reprojection Errors');

%% Visualize Initial Scores

figure;

plot(scores, 'LineWidth', 1.5);

xlabel('Hypothesis');
ylabel('Network Score');

title('Untrained Network Scores');

grid on;

%% Visualize Initial Probability Distribution

figure;

bar(probabilities);

xlabel('Hypothesis');
ylabel('Probability');

title('Untrained Hypothesis Selection Distribution');

grid on;

%% Compare Scores Against Ground-Truth Loss

figure;

scatter(sample.poseLosses, scores, 15, 'filled');

set(gca, 'XScale', 'log');

xlabel('Ground-Truth Pose Loss');
ylabel('Network Score');

title('Untrained Scores vs. Pose Loss');

grid on;

fprintf('\nScoring network test passed.\n');
