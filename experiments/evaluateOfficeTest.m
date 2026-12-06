clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

rng(cfg.seed);

startTime = tic;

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
    projectRoot, 'results', 'office', 'test');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

%% Load held-out test dataset

data = load(fullfile(datasetDir, 'testDataset.mat'));

testDataset = data.testDataset;

refinedTestDataset = useRefinedTargets(testDataset);

numScenes = numel(testDataset);

fprintf('Test scenes: %d\n', numScenes);

fprintf('Total hypotheses: %d\n', ...
    sum([testDataset.numHypotheses]));

%% Load frozen models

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

%% Define probabilistic models

modelNames = {
    'Log Componentwise'
    'Log DSAC Raw'
    'Log DSAC Refined'
    'Linear Componentwise'
    'Linear DSAC Refined'
};

models = {
    logComponentwise.net
    logDSACRaw.net
    logDSACRefined.net
    linearComponentwise.net
    linearDSAC.net
};

numModels = numel(models);

rawMetrics = cell(numModels, 1);
refinedMetrics = cell(numModels, 1);

%% Evaluate probabilistic models

fprintf('\n========== Probabilistic Models ==========\n');

for m = 1:numModels

    fprintf('\nEvaluating %s...\n', modelNames{m});

    rawMetrics{m} = evaluateDSAC( ...
        models{m}, testDataset, cfg);

    refinedMetrics{m} = evaluateDSAC( ...
        models{m}, refinedTestDataset, cfg);

    fprintf('Raw expected loss: %.6f\n', ...
        rawMetrics{m}.meanExpectedLoss);

    fprintf('Refined expected loss: %.6f\n', ...
        refinedMetrics{m}.meanExpectedLoss);

    fprintf('Raw expected success: %.2f%%\n', ...
        100 * rawMetrics{m}.meanExpectedSuccess);

    fprintf('Refined expected success: %.2f%%\n', ...
        100 * refinedMetrics{m}.meanExpectedSuccess);

    fprintf('Mean entropy: %.6f\n', ...
        rawMetrics{m}.meanEntropy);

end

%% Evaluate SoftAM

fprintf('\n========== SoftAM Models ==========\n');

logSoftAMMetrics = evaluateRefinedSoftAM( ...
    logSoftAM.net, testDataset, cfg);

linearSoftAMMetrics = evaluateRefinedSoftAM( ...
    linearSoftAM.net, testDataset, cfg);

%% Define main comparison methods

methodNames = {
    'Uniform Random'
    'Classical RANSAC'
    'Log Componentwise'
    'Log DSAC Raw'
    'Log DSAC Refined'
    'Log SoftAM'
    'Linear Componentwise'
    'Linear DSAC Refined'
    'Linear SoftAM'
    'Oracle Selection'
};

numMethods = numel(methodNames);

rawLoss = nan(numScenes, numMethods);
refinedLoss = nan(numScenes, numMethods);

rawSuccess = zeros(numScenes, numMethods);
refinedSuccess = zeros(numScenes, numMethods);

rawRotation = nan(numScenes, numMethods);
refinedRotation = nan(numScenes, numMethods);

rawTranslation = nan(numScenes, numMethods);
refinedTranslation = nan(numScenes, numMethods);

entropy = nan(numScenes, numMethods);

modelIndices = [3, 4, 5, 7, 8];

%% Store probabilistic model results

for m = 1:numModels

    idx = modelIndices(m);

    rawLoss(:, idx) = ...
        rawMetrics{m}.expectedLosses(:);

    refinedLoss(:, idx) = ...
        refinedMetrics{m}.expectedLosses(:);

    rawSuccess(:, idx) = ...
        rawMetrics{m}.expectedSuccess(:);

    refinedSuccess(:, idx) = ...
        refinedMetrics{m}.expectedSuccess(:);

    entropy(:, idx) = ...
        rawMetrics{m}.entropies(:);

end

%% Store SoftAM results

softamMetrics = {
    logSoftAMMetrics
    linearSoftAMMetrics
};

softamIndices = [6, 9];

for m = 1:2

    idx = softamIndices(m);

    metrics = softamMetrics{m};

    rawLoss(:, idx) = metrics.rawLosses(:);

    refinedLoss(:, idx) = metrics.refinedLosses(:);

    rawSuccess(:, idx) = metrics.rawSuccess(:);

    refinedSuccess(:, idx) = metrics.refinedSuccess(:);

    rawRotation(:, idx) = metrics.rawRotationErrors(:);

    refinedRotation(:, idx) = ...
        metrics.refinedRotationErrors(:);

    rawTranslation(:, idx) = ...
        metrics.rawTranslationErrors(:);

    refinedTranslation(:, idx) = ...
        metrics.refinedTranslationErrors(:);

    entropy(:, idx) = metrics.entropies(:);

end

%% Additional per-scene metrics

argmaxRawLoss = nan(numScenes, numModels);
argmaxRefinedLoss = nan(numScenes, numModels);

argmaxRawSuccess = zeros(numScenes, numModels);
argmaxRefinedSuccess = zeros(numScenes, numModels);

argmaxRawRotation = nan(numScenes, numModels);
argmaxRefinedRotation = nan(numScenes, numModels);

argmaxRawTranslation = nan(numScenes, numModels);
argmaxRefinedTranslation = nan(numScenes, numModels);

% Fixed draws for empirical sampled-pose statistics.
numSamplingDraws = 100;

sampledRawRotation = nan( ...
    numScenes, numSamplingDraws, numMethods);

sampledRefinedRotation = nan( ...
    numScenes, numSamplingDraws, numMethods);

sampledRawTranslation = nan( ...
    numScenes, numSamplingDraws, numMethods);

sampledRefinedTranslation = nan( ...
    numScenes, numSamplingDraws, numMethods);

%% Evaluate classical and oracle baselines

fprintf('\n========== Detailed Test Evaluation ==========\n');

for i = 1:numScenes

    sample = testDataset(i);
    refinedSample = refinedTestDataset(i);

    H = sample.numHypotheses;

    if H == 0
        continue;
    end

    %% Uniform random selection

    rawLoss(i, 1) = mean(sample.poseLosses);

    refinedLoss(i, 1) = ...
        mean(refinedSample.poseLosses);

    rawSuccess(i, 1) = ...
        mean(sample.successfulHypotheses);

    refinedSuccess(i, 1) = ...
        mean(refinedSample.successfulHypotheses);

    rawRotation(i, 1) = ...
        mean(sample.rotationErrors);

    refinedRotation(i, 1) = ...
        mean(refinedSample.rotationErrors);

    rawTranslation(i, 1) = ...
        mean(sample.translationErrors);

    refinedTranslation(i, 1) = ...
        mean(refinedSample.translationErrors);

    entropy(i, 1) = log(H);

    %% Classical RANSAC

    [~, bestIdx] = max(sample.inlierScores);

    rawLoss(i, 2) = sample.poseLosses(bestIdx);

    refinedLoss(i, 2) = ...
        refinedSample.poseLosses(bestIdx);

    rawSuccess(i, 2) = ...
        sample.successfulHypotheses(bestIdx);

    refinedSuccess(i, 2) = ...
        refinedSample.successfulHypotheses(bestIdx);

    rawRotation(i, 2) = ...
        sample.rotationErrors(bestIdx);

    refinedRotation(i, 2) = ...
        refinedSample.rotationErrors(bestIdx);

    rawTranslation(i, 2) = ...
        sample.translationErrors(bestIdx);

    refinedTranslation(i, 2) = ...
        refinedSample.translationErrors(bestIdx);

    %% Oracle selection

    [rawLoss(i, 10), rawOracleIdx] = ...
        min(sample.poseLosses);

    [refinedLoss(i, 10), refinedOracleIdx] = ...
        min(refinedSample.poseLosses);

    rawSuccess(i, 10) = ...
        sample.successfulHypotheses(rawOracleIdx);

    refinedSuccess(i, 10) = ...
        refinedSample.successfulHypotheses( ...
            refinedOracleIdx);

    rawRotation(i, 10) = ...
        sample.rotationErrors(rawOracleIdx);

    refinedRotation(i, 10) = ...
        refinedSample.rotationErrors( ...
            refinedOracleIdx);

    rawTranslation(i, 10) = ...
        sample.translationErrors(rawOracleIdx);

    refinedTranslation(i, 10) = ...
        refinedSample.translationErrors( ...
            refinedOracleIdx);

    %% Common random numbers for sampling

    rng(cfg.seed + 16000 + i);

    randomDraws = rand(1, numSamplingDraws);

    uniformIndices = min( ...
        floor(randomDraws * H) + 1, H);

    sampledRawRotation(i, :, 1) = ...
        sample.rotationErrors(uniformIndices);

    sampledRefinedRotation(i, :, 1) = ...
        refinedSample.rotationErrors(uniformIndices);

    sampledRawTranslation(i, :, 1) = ...
        sample.translationErrors(uniformIndices);

    sampledRefinedTranslation(i, :, 1) = ...
        refinedSample.translationErrors(uniformIndices);

    %% Learned score distributions

    features = preprocessErrors( ...
        sample.reprojectionErrors, cfg);

    dlX = dlarray(features, 'CB');

    for m = 1:numModels

        idx = modelIndices(m);

        scores = predict(models{m}, dlX);

        scores = double(extractdata(scores));
        scores = scores(:)';

        scores = scores / cfg.dsacTemperature;

        scores = scores - max(scores);

        probabilities = exp(scores);
        probabilities = probabilities / sum(probabilities);

        %% Expected rotation and translation errors

        rawRotation(i, idx) = sum( ...
            probabilities .* sample.rotationErrors);

        refinedRotation(i, idx) = sum( ...
            probabilities .* refinedSample.rotationErrors);

        rawTranslation(i, idx) = sum( ...
            probabilities .* sample.translationErrors);

        refinedTranslation(i, idx) = sum( ...
            probabilities .* ...
            refinedSample.translationErrors);

        %% Deterministic argmax evaluation

        [~, selectedIdx] = max(probabilities);

        argmaxRawLoss(i, m) = ...
            sample.poseLosses(selectedIdx);

        argmaxRefinedLoss(i, m) = ...
            refinedSample.poseLosses(selectedIdx);

        argmaxRawSuccess(i, m) = ...
            sample.successfulHypotheses(selectedIdx);

        argmaxRefinedSuccess(i, m) = ...
            refinedSample.successfulHypotheses( ...
                selectedIdx);

        argmaxRawRotation(i, m) = ...
            sample.rotationErrors(selectedIdx);

        argmaxRefinedRotation(i, m) = ...
            refinedSample.rotationErrors(selectedIdx);

        argmaxRawTranslation(i, m) = ...
            sample.translationErrors(selectedIdx);

        argmaxRefinedTranslation(i, m) = ...
            refinedSample.translationErrors(selectedIdx);

        %% Sample individual poses

        cumulativeProbabilities = cumsum(probabilities);

        cumulativeProbabilities(end) = 1;

        sampledIndices = zeros(1, numSamplingDraws);

        for d = 1:numSamplingDraws

            sampledIndices(d) = find( ...
                randomDraws(d) < cumulativeProbabilities, ...
                1, 'first');

        end

        sampledRawRotation(i, :, idx) = ...
            sample.rotationErrors(sampledIndices);

        sampledRefinedRotation(i, :, idx) = ...
            refinedSample.rotationErrors(sampledIndices);

        sampledRawTranslation(i, :, idx) = ...
            sample.translationErrors(sampledIndices);

        sampledRefinedTranslation(i, :, idx) = ...
            refinedSample.translationErrors(sampledIndices);

    end

    %% Progress

    fprintf('Scene %2d/%2d complete | Time: %.2f s\n', ...
        i, numScenes, toc(startTime));

end

%% Main quantitative comparison

meanRawLoss = mean(rawLoss, 1, 'omitnan')';

meanRefinedLoss = mean(refinedLoss, 1, 'omitnan')';

rawSuccessRate = 100 * mean(rawSuccess, 1)';

refinedSuccessRate = 100 * mean(refinedSuccess, 1)';

meanRawRotation = mean(rawRotation, 1, 'omitnan')';

meanRefinedRotation = ...
    mean(refinedRotation, 1, 'omitnan')';

meanRawTranslationCm = ...
    100 * mean(rawTranslation, 1, 'omitnan')';

meanRefinedTranslationCm = ...
    100 * mean(refinedTranslation, 1, 'omitnan')';

meanEntropy = mean(entropy, 1, 'omitnan')';

resultsTable = table( ...
    methodNames, ...
    meanRawLoss, meanRefinedLoss, ...
    rawSuccessRate, refinedSuccessRate, ...
    meanRawRotation, meanRefinedRotation, ...
    meanRawTranslationCm, meanRefinedTranslationCm, ...
    meanEntropy, ...
    'VariableNames', {
        'Method'
        'RawLoss'
        'RefinedLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
        'RawRotationDeg'
        'RefinedRotationDeg'
        'RawTranslationCm'
        'RefinedTranslationCm'
        'Entropy'
    });

fprintf('\n========== Main Test Results ==========\n');

disp(resultsTable);

%% Median individual-pose errors

medianRawRotation = nan(numMethods, 1);
medianRefinedRotation = nan(numMethods, 1);

medianRawTranslationCm = nan(numMethods, 1);
medianRefinedTranslationCm = nan(numMethods, 1);

probabilisticIndices = [1, modelIndices];

for m = 1:numMethods

    if ismember(m, probabilisticIndices)

        values = sampledRawRotation(:, :, m);
        medianRawRotation(m) = ...
            median(values(:), 'omitnan');

        values = sampledRefinedRotation(:, :, m);
        medianRefinedRotation(m) = ...
            median(values(:), 'omitnan');

        values = sampledRawTranslation(:, :, m);
        medianRawTranslationCm(m) = ...
            100 * median(values(:), 'omitnan');

        values = sampledRefinedTranslation(:, :, m);
        medianRefinedTranslationCm(m) = ...
            100 * median(values(:), 'omitnan');

    else

        medianRawRotation(m) = ...
            median(rawRotation(:, m), 'omitnan');

        medianRefinedRotation(m) = ...
            median(refinedRotation(:, m), 'omitnan');

        medianRawTranslationCm(m) = ...
            100 * median(rawTranslation(:, m), 'omitnan');

        medianRefinedTranslationCm(m) = ...
            100 * median(refinedTranslation(:, m), 'omitnan');

    end

end

medianTable = table( ...
    methodNames, ...
    medianRawRotation, ...
    medianRefinedRotation, ...
    medianRawTranslationCm, ...
    medianRefinedTranslationCm, ...
    'VariableNames', {
        'Method'
        'RawRotationDeg'
        'RefinedRotationDeg'
        'RawTranslationCm'
        'RefinedTranslationCm'
    });

fprintf('\n========== Median Pose Errors ==========\n');

disp(medianTable);

%% Argmax comparison

argmaxTable = table( ...
    modelNames, ...
    mean(argmaxRawLoss, 1, 'omitnan')', ...
    mean(argmaxRefinedLoss, 1, 'omitnan')', ...
    100 * mean(argmaxRawSuccess, 1)', ...
    100 * mean(argmaxRefinedSuccess, 1)', ...
    median(argmaxRefinedRotation, 1, 'omitnan')', ...
    100 * median(argmaxRefinedTranslation, 1, 'omitnan')', ...
    'VariableNames', {
        'Method'
        'RawLoss'
        'RefinedLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
        'MedianRefinedRotationDeg'
        'MedianRefinedTranslationCm'
    });

fprintf('\n========== Deterministic Argmax Results ==========\n');

disp(argmaxTable);

%% Figure 3(b) reproduction

entropyMethods = {
    'Componentwise'
    'SoftAM'
    'DSAC'
};

paperEntropy = [2.77; 1.95; 3.87];

logEntropy = [
    meanEntropy(3)
    meanEntropy(6)
    meanEntropy(5)
];

linearEntropy = [
    meanEntropy(7)
    meanEntropy(9)
    meanEntropy(8)
];

entropyTable = table( ...
    entropyMethods, ...
    paperEntropy, ...
    logEntropy, ...
    linearEntropy, ...
    'VariableNames', {
        'Method'
        'OriginalPaper'
        'LogTargets'
        'LinearTargets'
    });

fprintf('\n========== Figure 3(b) Comparison ==========\n');

disp(entropyTable);

%% Refinement-aware DSAC ablation

ablationIndices = [3, 4, 5];

refinementAblationTable = table( ...
    methodNames(ablationIndices), ...
    meanRawLoss(ablationIndices), ...
    meanRefinedLoss(ablationIndices), ...
    rawSuccessRate(ablationIndices), ...
    refinedSuccessRate(ablationIndices), ...
    meanEntropy(ablationIndices), ...
    'VariableNames', {
        'Method'
        'RawLoss'
        'RefinedLoss'
        'RawSuccessPercent'
        'RefinedSuccessPercent'
        'Entropy'
    });

fprintf('\n========== Refinement-Aware Ablation ==========\n');

disp(refinementAblationTable);

%% Save results

elapsedTime = toc(startTime);

save(fullfile(outputDir, 'office_test_results.mat'), ...
    'cfg', 'numScenes', 'numSamplingDraws', ...
    'methodNames', 'modelNames', ...
    'rawMetrics', 'refinedMetrics', ...
    'logSoftAMMetrics', 'linearSoftAMMetrics', ...
    'rawLoss', 'refinedLoss', ...
    'rawSuccess', 'refinedSuccess', ...
    'rawRotation', 'refinedRotation', ...
    'rawTranslation', 'refinedTranslation', ...
    'entropy', ...
    'sampledRawRotation', ...
    'sampledRefinedRotation', ...
    'sampledRawTranslation', ...
    'sampledRefinedTranslation', ...
    'argmaxRawLoss', 'argmaxRefinedLoss', ...
    'argmaxRawSuccess', 'argmaxRefinedSuccess', ...
    'argmaxRawRotation', 'argmaxRefinedRotation', ...
    'argmaxRawTranslation', 'argmaxRefinedTranslation', ...
    'resultsTable', 'medianTable', 'argmaxTable', ...
    'entropyTable', 'refinementAblationTable', ...
    'elapsedTime', '-v7.3');

%% Export tables

writetable(resultsTable, ...
    fullfile(outputDir, 'main_results.csv'));

writetable(medianTable, ...
    fullfile(outputDir, 'median_pose_errors.csv'));

writetable(argmaxTable, ...
    fullfile(outputDir, 'argmax_results.csv'));

writetable(entropyTable, ...
    fullfile(outputDir, 'entropy_comparison.csv'));

writetable(refinementAblationTable, ...
    fullfile(outputDir, 'refinement_ablation.csv'));

%% Figure 3(b) comparison plot

fig = figure('Color', 'w', ...
    'Name', 'Figure 3b Reproduction');

bar([paperEntropy, logEntropy, linearEntropy]);

set(gca, ...
    'XTick', 1:3, ...
    'XTickLabel', entropyMethods);

ylabel('Mean entropy (nats)');
title('Hypothesis Selection Entropy');

legend({
    'Original Paper'
    'Ours: Log Targets'
    'Ours: Linear Targets'
}, 'Location', 'best');

ylim([0, log(cfg.numHypotheses) + 0.3]);

grid on;

exportgraphics(fig, ...
    fullfile(outputDir, 'figure3b_comparison.png'), ...
    'Resolution', 300);

exportgraphics(fig, ...
    fullfile(outputDir, 'figure3b_comparison.pdf'), ...
    'ContentType', 'vector');

%% Localization success comparison

plotIndices = 2:9;

fig = figure('Color', 'w', ...
    'Name', 'Test Localization Success');

bar([
    rawSuccessRate(plotIndices), ...
    refinedSuccessRate(plotIndices)
]);

set(gca, ...
    'XTick', 1:numel(plotIndices), ...
    'XTickLabel', methodNames(plotIndices));

xtickangle(35);

ylabel('Localization success (%)');

legend({'Before Refinement', 'After Refinement'}, ...
    'Location', 'best');

ylim([0, 105]);

grid on;

exportgraphics(fig, ...
    fullfile(outputDir, 'test_success.png'), ...
    'Resolution', 300);

%% Pose loss comparison

fig = figure('Color', 'w', ...
    'Name', 'Test Pose Loss');

bar([
    meanRawLoss(plotIndices), ...
    meanRefinedLoss(plotIndices)
]);

set(gca, ...
    'YScale', 'log', ...
    'XTick', 1:numel(plotIndices), ...
    'XTickLabel', methodNames(plotIndices));

xtickangle(35);

ylabel('Mean pose loss');

legend({'Before Refinement', 'After Refinement'}, ...
    'Location', 'best');

grid on;

exportgraphics(fig, ...
    fullfile(outputDir, 'test_pose_loss.png'), ...
    'Resolution', 300);

%% Summary

fprintf('\nTotal execution time: %.2f seconds\n', ...
    toc(startTime));

fprintf('Results saved to:\n%s\n', outputDir);

fprintf('\nOffice test evaluation complete.\n');