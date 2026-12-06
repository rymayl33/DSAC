clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

smokeTest = false;

if smokeTest
    hypothesisCounts = [8, 32, 256];
    numRepeats = 2;
    maxScenes = 3;
else
    hypothesisCounts = [4, 8, 16, 32, 64, 128, 256];
    numRepeats = 10;
    maxScenes = inf;
end

%% Paths

datasetDir = fullfile( ...
    projectRoot, 'data', 'processed', ...
    'office', 'refined');

checkpointDir = fullfile( ...
    projectRoot, 'results', ...
    'checkpoints', 'office');

linearCheckpointDir = fullfile( ...
    checkpointDir, 'linear_targets');

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

%% Load cached validation dataset

data = load(fullfile(datasetDir, 'valDataset.mat'));

dataset = data.valDataset;

numScenes = min(numel(dataset), maxScenes);

dataset = dataset(1:numScenes);

%% Load frozen networks

logComponentwise = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

logDSACRaw = load(fullfile( ...
    checkpointDir, 'dsac_best.mat'));

logDSACRefined = load(fullfile( ...
    checkpointDir, 'dsac_refined_best.mat'));

logSoftAM = load(fullfile( ...
    checkpointDir, 'softam_best.mat'));

linearComponentwise = load(fullfile( ...
    linearCheckpointDir, 'componentwise_best.mat'));

linearDSAC = load(fullfile( ...
    linearCheckpointDir, 'dsac_refined_best.mat'));

linearSoftAM = load(fullfile( ...
    linearCheckpointDir, 'softam_best.mat'));

%% Methods

methodNames = {
    'Classical RANSAC'
    'Log Componentwise'
    'Log DSAC Raw'
    'Log DSAC Refined'
    'Log SoftAM'
    'Linear Componentwise'
    'Linear DSAC'
    'Linear SoftAM'
};

dsacModels = {
    logComponentwise.net
    logDSACRaw.net
    logDSACRefined.net
    linearComponentwise.net
    linearDSAC.net
};

dsacIndices = [2, 3, 4, 6, 7];

softamModels = {
    logSoftAM.net
    linearSoftAM.net
};

softamIndices = [5, 8];

numMethods = numel(methodNames);
numCounts = numel(hypothesisCounts);

%% Allocate results

resultSize = [
    numCounts, numScenes, numRepeats, numMethods
];

rawLoss = nan(resultSize);
refinedLoss = nan(resultSize);

rawSuccess = zeros(resultSize);
refinedSuccess = zeros(resultSize);

entropy = nan(resultSize);
normalizedEntropy = nan(resultSize);

oracleRawSuccess = zeros( ...
    numCounts, numScenes, numRepeats);

oracleRefinedSuccess = zeros( ...
    numCounts, numScenes, numRepeats);

actualCounts = zeros( ...
    numCounts, numScenes, numRepeats);

%% Main experiment

startTime = tic;

for i = 1:numScenes

    fullSample = dataset(i);
    H = fullSample.numHypotheses;

    if H == 0
        continue;
    end

    fprintf('\n========== Scene %d/%d ==========\n', ...
        i, numScenes);

    for rep = 1:numRepeats

        % Same permutation for every hypothesis count
        % within this scene and repetition.
        rng(cfg.seed + 12000 + ...
            (i - 1) * numRepeats + rep);

        permutation = randperm(H);

        for k = 1:numCounts

            count = min(hypothesisCounts(k), H);

            indices = permutation(1:count);

            actualCounts(k, i, rep) = count;

            %% Extract common hypothesis subset

            sample = subsetHypotheses( ...
                fullSample, indices);

            refinedSample = useRefinedTargets(sample);

            %% Oracle selection

            oracleRawSuccess(k, i, rep) = ...
                any(sample.successfulHypotheses);

            oracleRefinedSuccess(k, i, rep) = ...
                any(refinedSample.successfulHypotheses);

            %% Classical RANSAC

            [~, bestIdx] = max(sample.inlierScores);

            rawLoss(k, i, rep, 1) = ...
                sample.poseLosses(bestIdx);

            refinedLoss(k, i, rep, 1) = ...
                refinedSample.poseLosses(bestIdx);

            rawSuccess(k, i, rep, 1) = ...
                sample.successfulHypotheses(bestIdx);

            refinedSuccess(k, i, rep, 1) = ...
                refinedSample.successfulHypotheses(bestIdx);

            %% Probabilistic selection

            for m = 1:numel(dsacModels)

                idx = dsacIndices(m);

                rawMetrics = evaluateDSAC( ...
                    dsacModels{m}, sample, cfg);

                refinedMetrics = evaluateDSAC( ...
                    dsacModels{m}, refinedSample, cfg);

                rawLoss(k, i, rep, idx) = ...
                    rawMetrics.meanExpectedLoss;

                refinedLoss(k, i, rep, idx) = ...
                    refinedMetrics.meanExpectedLoss;

                rawSuccess(k, i, rep, idx) = ...
                    rawMetrics.meanExpectedSuccess;

                refinedSuccess(k, i, rep, idx) = ...
                    refinedMetrics.meanExpectedSuccess;

                entropy(k, i, rep, idx) = ...
                    rawMetrics.meanEntropy;

            end

            %% SoftAM

            softamCfg = cfg;

            % Keep refinement randomness consistent
            % across methods and hypothesis counts.
            softamCfg.seed = cfg.seed + 14000 + ...
                (i - 1) * numRepeats + rep;

            for m = 1:numel(softamModels)

                idx = softamIndices(m);

                metrics = evaluateRefinedSoftAM( ...
                    softamModels{m}, sample, softamCfg);

                rawLoss(k, i, rep, idx) = ...
                    metrics.meanRawLoss;

                refinedLoss(k, i, rep, idx) = ...
                    metrics.meanRefinedLoss;

                rawSuccess(k, i, rep, idx) = ...
                    metrics.rawSuccessRate;

                refinedSuccess(k, i, rep, idx) = ...
                    metrics.refinedSuccessRate;

                entropy(k, i, rep, idx) = ...
                    metrics.meanEntropy;

            end

            %% Normalize entropy

            if count > 1

                normalizedEntropy(k, i, rep, :) = ...
                    entropy(k, i, rep, :) / log(count);

            end

        end

        fprintf('Repeat %d/%d complete | Time: %.2f s\n', ...
            rep, numRepeats, toc(startTime));

    end

end

%% Aggregate results

meanRawLoss = reshape( ...
    mean(rawLoss, [2, 3], 'omitnan'), ...
    numCounts, numMethods);

meanRefinedLoss = reshape( ...
    mean(refinedLoss, [2, 3], 'omitnan'), ...
    numCounts, numMethods);

meanRawSuccess = 100 * reshape( ...
    mean(rawSuccess, [2, 3]), ...
    numCounts, numMethods);

meanRefinedSuccess = 100 * reshape( ...
    mean(refinedSuccess, [2, 3]), ...
    numCounts, numMethods);

meanEntropy = reshape( ...
    mean(entropy, [2, 3], 'omitnan'), ...
    numCounts, numMethods);

meanNormalizedEntropy = reshape( ...
    mean(normalizedEntropy, [2, 3], 'omitnan'), ...
    numCounts, numMethods);

meanOracleRawSuccess = 100 * reshape( ...
    mean(oracleRawSuccess, [2, 3]), [], 1);

meanOracleRefinedSuccess = 100 * reshape( ...
    mean(oracleRefinedSuccess, [2, 3]), [], 1);

%% Display results

variableNames = matlab.lang.makeValidName(methodNames);

tableNames = [
    {'HypothesisCount'}, variableNames(:)'
];

fprintf('\n========== Raw Pose Loss ==========\n');

disp(array2table( ...
    [hypothesisCounts(:), meanRawLoss], ...
    'VariableNames', tableNames));

fprintf('\n========== Refined Pose Loss ==========\n');

disp(array2table( ...
    [hypothesisCounts(:), meanRefinedLoss], ...
    'VariableNames', tableNames));

fprintf('\n========== Raw Localization Success ==========\n');

disp(array2table( ...
    [hypothesisCounts(:), meanRawSuccess], ...
    'VariableNames', tableNames));

fprintf('\n========== Refined Localization Success ==========\n');

disp(array2table( ...
    [hypothesisCounts(:), meanRefinedSuccess], ...
    'VariableNames', tableNames));

fprintf('\n========== Normalized Entropy ==========\n');

disp(array2table( ...
    [hypothesisCounts(:), meanNormalizedEntropy], ...
    'VariableNames', tableNames));

fprintf('\n========== Oracle Success ==========\n');

disp(table( ...
    hypothesisCounts(:), ...
    meanOracleRawSuccess, ...
    meanOracleRefinedSuccess, ...
    'VariableNames', {
        'HypothesisCount'
        'RawOracleSuccess'
        'RefinedOracleSuccess'
    }));

%% Save results

elapsedTime = toc(startTime);

if smokeTest
    filename = 'hypothesis_count_smoke.mat';
else
    filename = 'hypothesis_count.mat';
end

save(fullfile(outputDir, filename), ...
    'cfg', 'smokeTest', ...
    'hypothesisCounts', 'numScenes', ...
    'numRepeats', 'methodNames', ...
    'rawLoss', 'refinedLoss', ...
    'rawSuccess', 'refinedSuccess', ...
    'entropy', 'normalizedEntropy', ...
    'meanRawLoss', 'meanRefinedLoss', ...
    'meanRawSuccess', 'meanRefinedSuccess', ...
    'meanEntropy', 'meanNormalizedEntropy', ...
    'oracleRawSuccess', 'oracleRefinedSuccess', ...
    'meanOracleRawSuccess', ...
    'meanOracleRefinedSuccess', ...
    'actualCounts', 'elapsedTime', '-v7.3');

%% Plot localization success

figure('Color', 'w', ...
    'Name', 'Hypothesis Count Success');

subplot(1, 2, 1);

semilogx(hypothesisCounts, meanRawSuccess, ...
    '-o', 'LineWidth', 1.5);

hold on;

semilogx(hypothesisCounts, meanOracleRawSuccess, ...
    'k--', 'LineWidth', 2);

xlabel('Number of hypotheses');
ylabel('Localization success (%)');
title('Before Refinement');

xticks(hypothesisCounts);
ylim([0, 105]);
grid on;

legend([methodNames; {'Oracle Selection'}], ...
    'Location', 'best');

subplot(1, 2, 2);

semilogx(hypothesisCounts, meanRefinedSuccess, ...
    '-o', 'LineWidth', 1.5);

hold on;

semilogx(hypothesisCounts, ...
    meanOracleRefinedSuccess, ...
    'k--', 'LineWidth', 2);

xlabel('Number of hypotheses');
ylabel('Localization success (%)');
title('After Refinement');

xticks(hypothesisCounts);
ylim([0, 105]);
grid on;

legend([methodNames; {'Oracle Selection'}], ...
    'Location', 'best');

%% Plot pose loss

figure('Color', 'w', ...
    'Name', 'Hypothesis Count Pose Loss');

subplot(1, 2, 1);

loglog(hypothesisCounts, meanRawLoss, ...
    '-o', 'LineWidth', 1.5);

xlabel('Number of hypotheses');
ylabel('Mean pose loss');
title('Before Refinement');

xticks(hypothesisCounts);
grid on;

legend(methodNames, 'Location', 'best');

subplot(1, 2, 2);

loglog(hypothesisCounts, meanRefinedLoss, ...
    '-o', 'LineWidth', 1.5);

xlabel('Number of hypotheses');
ylabel('Mean pose loss');
title('After Refinement');

xticks(hypothesisCounts);
grid on;

legend(methodNames, 'Location', 'best');

%% Plot normalized entropy

figure('Color', 'w', ...
    'Name', 'Hypothesis Count Entropy');

semilogx(hypothesisCounts, ...
    meanNormalizedEntropy(:, 2:end), ...
    '-o', 'LineWidth', 1.5);

xlabel('Number of hypotheses');
ylabel('Normalized entropy');
title('Hypothesis Selection Entropy');

xticks(hypothesisCounts);
ylim([0, 1.05]);
grid on;

legend(methodNames(2:end), 'Location', 'best');

%% Summary

fprintf('\nTotal execution time: %.2f minutes\n', ...
    elapsedTime / 60);

fprintf('Results saved to:\n%s\n', ...
    fullfile(outputDir, filename));

fprintf('\nHypothesis count experiment complete.\n');