clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

smokeTest = false;

if smokeTest
    outlierRatios = [0.3, 0.6, 0.9];
    numScenes = 5;
else
    outlierRatios = 0:0.1:0.9;
    numScenes = 20;
end

cfg.noiseStd = 1.5;

%% Paths

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', 'office');

linearCheckpointDir = fullfile( ...
    checkpointDir, 'linear_targets');

outputDir = fullfile( ...
    projectRoot, 'results', 'office');

%% Load frozen models

logComponentwise = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'));

logDSAC = load(fullfile( ...
    checkpointDir, 'dsac_refined_best.mat'));

logSoftAM = load(fullfile( ...
    checkpointDir, 'softam_best.mat'));

linearComponentwise = load(fullfile( ...
    linearCheckpointDir, 'componentwise_best.mat'));

linearDSAC = load(fullfile( ...
    linearCheckpointDir, 'dsac_refined_best.mat'));

linearSoftAM = load(fullfile( ...
    linearCheckpointDir, 'softam_best.mat'));

%% Select validation frames

frames = sampleOfficeFrames( ...
    cfg.officeValSeqs, ...
    numScenes, cfg, cfg.seed + 7000);

%% Define methods

methodNames = {
    'Classical RANSAC'
    'Log Componentwise'
    'Log DSAC'
    'Log SoftAM'
    'Linear Componentwise'
    'Linear DSAC'
    'Linear SoftAM'
};

dsacModels = {
    logComponentwise.net
    logDSAC.net
    linearComponentwise.net
    linearDSAC.net
};

dsacIndices = [2, 3, 5, 6];

softamModels = {
    logSoftAM.net
    linearSoftAM.net
};

softamIndices = [4, 7];

numMethods = numel(methodNames);
numRatios = numel(outlierRatios);

%% Allocate results

rawLoss = nan(numRatios, numScenes, numMethods);
refinedLoss = nan(numRatios, numScenes, numMethods);

rawSuccess = zeros(numRatios, numScenes, numMethods);
refinedSuccess = zeros(numRatios, numScenes, numMethods);

entropy = nan(numRatios, numScenes, numMethods);

acceptedHypotheses = zeros(numRatios, numScenes);
samplingAttempts = zeros(numRatios, numScenes);

oracleRawSuccess = zeros(numRatios, numScenes);
oracleRefinedSuccess = zeros(numRatios, numScenes);

oracleRawLoss = nan(numRatios, numScenes);
oracleRefinedLoss = nan(numRatios, numScenes);

%% Main experiment

startTime = tic;

for r = 1:numRatios

    cfg.outlierRatio = outlierRatios(r);

    fprintf('\n========== Outlier Ratio: %.0f%% ==========\n', ...
        100 * cfg.outlierRatio);

    for i = 1:numScenes

        %% Generate scene

        % Keep frame selection and initial randomness
        % consistent across outlier ratios.
        rng(cfg.seed + 8000 + i);

        sequence = frames(i, 1);
        frameIdx = frames(i, 2);

        scene = generateOfficeScene( ...
            cfg, sequence, frameIdx);

        %% Generate common hypothesis pool

        rng(cfg.seed + 9000 + i);

        [hypotheses, stats] = ...
            generateDiverseHypotheses(scene, cfg);

        H = numel(hypotheses);

        acceptedHypotheses(r, i) = H;
        samplingAttempts(r, i) = stats.numAttempts;

        if H == 0

            fprintf('Scene %d/%d | No valid hypotheses\n', ...
                i, numScenes);

            continue;

        end

        %% Construct single-scene dataset

        sample = struct();

        sample.scene = scene;
        sample.hypotheses = hypotheses;
        sample.numHypotheses = H;

        sample.reprojectionErrors = ...
            zeros(cfg.numPoints, H);

        sample.rotations = zeros(3, 3, H);
        sample.translations = zeros(3, H);

        sample.poseLosses = zeros(1, H);
        sample.rotationErrors = zeros(1, H);
        sample.translationErrors = zeros(1, H);

        sample.inlierScores = zeros(1, H);
        sample.successfulHypotheses = false(1, H);

        for h = 1:H

            sample.reprojectionErrors(:, h) = ...
                hypotheses(h).errors(:);

            sample.rotations(:, :, h) = ...
                hypotheses(h).R;

            sample.translations(:, h) = ...
                hypotheses(h).t(:);

            [rotErr, transErr, loss] = poseError( ...
                hypotheses(h).R, hypotheses(h).t, ...
                scene.R, scene.t);

            sample.rotationErrors(h) = rotErr;
            sample.translationErrors(h) = transErr;
            sample.poseLosses(h) = loss;

            sample.inlierScores(h) = sum( ...
                hypotheses(h).errors < ...
                cfg.inlierThreshold);

            sample.successfulHypotheses(h) = ...
                rotErr < cfg.rotationThreshold && ...
                transErr < cfg.translationThreshold;

        end

        %% Cache refined hypotheses

        refinementSeed = ...
            cfg.seed + 10000 + ...
            (r - 1) * numScenes + i;

        [cachedSample, ~] = cacheRefinedHypotheses( ...
            sample, cfg, refinementSeed);

        refinedSample = ...
            useRefinedTargets(cachedSample);

        %% Oracle hypothesis quality

        oracleRawSuccess(r, i) = ...
            any(sample.successfulHypotheses);

        oracleRefinedSuccess(r, i) = ...
            any(refinedSample.successfulHypotheses);

        oracleRawLoss(r, i) = ...
            min(sample.poseLosses);

        oracleRefinedLoss(r, i) = ...
            min(refinedSample.poseLosses);

        %% Classical RANSAC

        [~, bestIdx] = max(sample.inlierScores);

        rawLoss(r, i, 1) = ...
            sample.poseLosses(bestIdx);

        refinedLoss(r, i, 1) = ...
            refinedSample.poseLosses(bestIdx);

        rawSuccess(r, i, 1) = ...
            sample.successfulHypotheses(bestIdx);

        refinedSuccess(r, i, 1) = ...
            refinedSample.successfulHypotheses(bestIdx);

        %% Componentwise and DSAC methods

        for m = 1:numel(dsacModels)

            idx = dsacIndices(m);

            rawMetrics = evaluateDSAC( ...
                dsacModels{m}, sample, cfg);

            refinedMetrics = evaluateDSAC( ...
                dsacModels{m}, refinedSample, cfg);

            rawLoss(r, i, idx) = ...
                rawMetrics.meanExpectedLoss;

            refinedLoss(r, i, idx) = ...
                refinedMetrics.meanExpectedLoss;

            rawSuccess(r, i, idx) = ...
                rawMetrics.meanExpectedSuccess;

            refinedSuccess(r, i, idx) = ...
                refinedMetrics.meanExpectedSuccess;

            entropy(r, i, idx) = ...
                rawMetrics.meanEntropy;

        end

        %% SoftAM methods

        for m = 1:numel(softamModels)

            idx = softamIndices(m);

            softamCfg = cfg;

            % Give each scene a reproducible refinement seed.
            % Both SoftAM models use the same seed.
            softamCfg.seed = refinementSeed;

            metrics = evaluateRefinedSoftAM( ...
                softamModels{m}, sample, softamCfg);

            rawLoss(r, i, idx) = ...
                metrics.meanRawLoss;

            refinedLoss(r, i, idx) = ...
                metrics.meanRefinedLoss;

            rawSuccess(r, i, idx) = ...
                metrics.rawSuccessRate;

            refinedSuccess(r, i, idx) = ...
                metrics.refinedSuccessRate;

            entropy(r, i, idx) = ...
                metrics.meanEntropy;

        end

        %% Progress

        fprintf(['Scene %2d/%2d | ' ...
            'Hypotheses: %3d | Attempts: %5d | ' ...
            'RANSAC: %.3f | DSAC: %.3f | ' ...
            'SoftAM: %.3f | Time: %.2f s\n'], ...
            i, numScenes, H, stats.numAttempts, ...
            refinedLoss(r, i, 1), ...
            refinedLoss(r, i, 3), ...
            refinedLoss(r, i, 4), ...
            toc(startTime));

    end

end

%% Aggregate results

meanRawLoss = reshape( ...
    mean(rawLoss, 2, 'omitnan'), ...
    numRatios, numMethods);

meanRefinedLoss = reshape( ...
    mean(refinedLoss, 2, 'omitnan'), ...
    numRatios, numMethods);

meanRawSuccess = 100 * reshape( ...
    mean(rawSuccess, 2), ...
    numRatios, numMethods);

meanRefinedSuccess = 100 * reshape( ...
    mean(refinedSuccess, 2), ...
    numRatios, numMethods);

meanEntropy = reshape( ...
    mean(entropy, 2, 'omitnan'), ...
    numRatios, numMethods);

meanAccepted = mean(acceptedHypotheses, 2);
meanAttempts = mean(samplingAttempts, 2);

emptyScenes = sum(acceptedHypotheses == 0, 2);

meanOracleRawSuccess = ...
    100 * mean(oracleRawSuccess, 2);

meanOracleRefinedSuccess = ...
    100 * mean(oracleRefinedSuccess, 2);

meanOracleRawLoss = ...
    mean(oracleRawLoss, 2, 'omitnan');

meanOracleRefinedLoss = ...
    mean(oracleRefinedLoss, 2, 'omitnan');

%% Display results

variableNames = matlab.lang.makeValidName(methodNames);

tableNames = [{'OutlierPercent'}, variableNames(:)'];

fprintf('\n========== Raw Pose Loss ==========\n');

disp(array2table( ...
    [100 * outlierRatios(:), meanRawLoss], ...
    'VariableNames', tableNames));

fprintf('\n========== Refined Pose Loss ==========\n');

disp(array2table( ...
    [100 * outlierRatios(:), meanRefinedLoss], ...
    'VariableNames', tableNames));

fprintf('\n========== Raw Localization Success ==========\n');

disp(array2table( ...
    [100 * outlierRatios(:), meanRawSuccess], ...
    'VariableNames', tableNames));

fprintf('\n========== Refined Localization Success ==========\n');

disp(array2table( ...
    [100 * outlierRatios(:), meanRefinedSuccess], ...
    'VariableNames', tableNames));

fprintf('\n========== Hypothesis Generation ==========\n');

generationTable = table( ...
    100 * outlierRatios(:), ...
    meanAccepted, meanAttempts, emptyScenes, ...
    meanOracleRawSuccess, ...
    meanOracleRefinedSuccess, ...
    'VariableNames', {
        'OutlierPercent'
        'MeanAccepted'
        'MeanAttempts'
        'EmptyScenes'
        'OracleRawSuccess'
        'OracleRefinedSuccess'
    });

disp(generationTable);

%% Save results before plotting

elapsedTime = toc(startTime);

if smokeTest
    filename = 'outlier_robustness_smoke.mat';
else
    filename = 'outlier_robustness.mat';
end

save(fullfile(outputDir, filename), ...
    'cfg', 'frames', 'smokeTest', ...
    'outlierRatios', 'methodNames', ...
    'rawLoss', 'refinedLoss', ...
    'rawSuccess', 'refinedSuccess', ...
    'entropy', ...
    'meanRawLoss', 'meanRefinedLoss', ...
    'meanRawSuccess', 'meanRefinedSuccess', ...
    'meanEntropy', ...
    'acceptedHypotheses', 'samplingAttempts', ...
    'meanAccepted', 'meanAttempts', ...
    'emptyScenes', ...
    'oracleRawSuccess', 'oracleRefinedSuccess', ...
    'oracleRawLoss', 'oracleRefinedLoss', ...
    'meanOracleRawSuccess', ...
    'meanOracleRefinedSuccess', ...
    'meanOracleRawLoss', ...
    'meanOracleRefinedLoss', ...
    'generationTable', ...
    'elapsedTime', '-v7.3');

%% Plot localization success

figure('Color', 'w', ...
    'Name', 'Outlier Robustness');

subplot(1, 2, 1);

plot(100 * outlierRatios, meanRawSuccess, ...
    '-o', 'LineWidth', 1.5);

hold on;

plot(100 * outlierRatios, meanOracleRawSuccess, ...
    'k--', 'LineWidth', 2);

xlabel('Outlier ratio (%)');
ylabel('Localization success (%)');
title('Before Refinement');

ylim([0, 105]);
grid on;

legend([methodNames; {'Oracle Selection'}], ...
    'Location', 'best');

subplot(1, 2, 2);

plot(100 * outlierRatios, meanRefinedSuccess, ...
    '-o', 'LineWidth', 1.5);

hold on;

plot(100 * outlierRatios, ...
    meanOracleRefinedSuccess, ...
    'k--', 'LineWidth', 2);

xlabel('Outlier ratio (%)');
ylabel('Localization success (%)');
title('After Refinement');

ylim([0, 105]);
grid on;

legend([methodNames; {'Oracle Selection'}], ...
    'Location', 'best');

%% Plot pose loss

figure('Color', 'w', ...
    'Name', 'Outlier Pose Loss');

subplot(1, 2, 1);

semilogy(100 * outlierRatios, meanRawLoss, ...
    '-o', 'LineWidth', 1.5);

xlabel('Outlier ratio (%)');
ylabel('Mean pose loss');
title('Before Refinement');

grid on;
legend(methodNames, 'Location', 'best');

subplot(1, 2, 2);

semilogy(100 * outlierRatios, meanRefinedLoss, ...
    '-o', 'LineWidth', 1.5);

xlabel('Outlier ratio (%)');
ylabel('Mean pose loss');
title('After Refinement');

grid on;
legend(methodNames, 'Location', 'best');

%% Plot hypothesis generation

figure('Color', 'w', ...
    'Name', 'Hypothesis Generation Robustness');

subplot(1, 2, 1);

plot(100 * outlierRatios, meanAccepted, ...
    '-o', 'LineWidth', 1.5);

xlabel('Outlier ratio (%)');
ylabel('Mean accepted hypotheses');
title('Valid Hypothesis Count');

grid on;

subplot(1, 2, 2);

plot(100 * outlierRatios, meanAttempts, ...
    '-o', 'LineWidth', 1.5);

xlabel('Outlier ratio (%)');
ylabel('Mean sampling attempts');
title('Sampling Cost');

grid on;

%% Summary

fprintf('\nTotal execution time: %.2f minutes\n', ...
    elapsedTime / 60);

fprintf('Results saved to:\n%s\n', ...
    fullfile(outputDir, filename));

fprintf('\nOutlier robustness experiment complete.\n');