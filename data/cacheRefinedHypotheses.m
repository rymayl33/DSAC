function [dataset, stats] = cacheRefinedHypotheses(dataset, cfg, seed)
% Precompute refined poses and pose losses for fixed hypotheses.
% Preserve all original hypothesis fields and losses.

numScenes = numel(dataset);

totalHypotheses = 0;
numRefined = 0;
numSkipped = 0;
numFailed = 0;

startTime = tic;

% Preserve the caller's random number generator state
originalRng = rng;
cleanup = onCleanup(@() rng(originalRng));

for i = 1:numScenes

    scene = dataset(i).scene;
    hypotheses = dataset(i).hypotheses;

    H = numel(hypotheses);

    refinedHypotheses = hypotheses;

    refinedRotationErrors = dataset(i).rotationErrors;
    refinedTranslationErrors = dataset(i).translationErrors;
    refinedPoseLosses = dataset(i).poseLosses;

    refinementApplied = false(1, H);
    refinementFailed = false(1, H);

    sceneRefined = 0;
    sceneSkipped = 0;
    sceneFailed = 0;

    for h = 1:H

        totalHypotheses = totalHypotheses + 1;

        hypothesis = hypotheses(h);

        numInliers = sum( ...
            hypothesis.errors < cfg.inlierThreshold);

        % Existing refinePose stops when fewer than
        % 50 inliers are available.
        if numInliers < 50

            numSkipped = numSkipped + 1;
            sceneSkipped = sceneSkipped + 1;

            continue;

        end

        % Deterministic refinement for each hypothesis
        rng(seed + (i-1)*cfg.numHypotheses + h);

        try

            refined = refinePose( ...
                hypothesis, scene, cfg);

            [rotError, transError, loss] = poseError( ...
                refined.R, refined.t, scene.R, scene.t);

            if ~all(isfinite([rotError, transError, loss]))

                error('Nonfinite refined pose loss.');

            end

            refinedHypotheses(h) = refined;

            refinedRotationErrors(h) = rotError;
            refinedTranslationErrors(h) = transError;
            refinedPoseLosses(h) = loss;

            refinementApplied(h) = true;

            numRefined = numRefined + 1;
            sceneRefined = sceneRefined + 1;

        catch ME

            % Retain original hypothesis if refinement fails.
            refinementFailed(h) = true;

            numFailed = numFailed + 1;
            sceneFailed = sceneFailed + 1;

            warning('Scene %d, hypothesis %d: %s', ...
                i, h, ME.message);

        end

    end

    refinedSuccess = ...
        refinedRotationErrors < cfg.rotationThreshold & ...
        refinedTranslationErrors < cfg.translationThreshold;

    %% Preserve original data and add refined fields

    dataset(i).refinedHypotheses = refinedHypotheses;

    dataset(i).refinedRotationErrors = ...
        refinedRotationErrors;

    dataset(i).refinedTranslationErrors = ...
        refinedTranslationErrors;

    dataset(i).refinedPoseLosses = refinedPoseLosses;

    dataset(i).refinedSuccessfulHypotheses = ...
        refinedSuccess;

    dataset(i).refinementApplied = refinementApplied;
    dataset(i).refinementFailed = refinementFailed;

    %% Print scene statistics

    fprintf(['Scene %3d/%3d | Refined: %3d | ' ...
             'Skipped: %3d | Failed: %3d | ' ...
             'Success: %.2f%% -> %.2f%% | Time: %.2f s\n'], ...
        i, numScenes, ...
        sceneRefined, sceneSkipped, sceneFailed, ...
        100 * mean(dataset(i).successfulHypotheses), ...
        100 * mean(refinedSuccess), ...
        toc(startTime));

end

%% Summary

stats.numScenes = numScenes;
stats.totalHypotheses = totalHypotheses;
stats.numRefined = numRefined;
stats.numSkipped = numSkipped;
stats.numFailed = numFailed;
stats.elapsedTime = toc(startTime);

fprintf('\n========== Refinement Cache Summary ==========\n');

fprintf('Scenes: %d\n', numScenes);
fprintf('Total hypotheses: %d\n', totalHypotheses);
fprintf('Refined hypotheses: %d\n', numRefined);
fprintf('Skipped hypotheses: %d\n', numSkipped);
fprintf('Failed refinements: %d\n', numFailed);
fprintf('Total time: %.2f seconds\n', stats.elapsedTime);

end