function metrics = evaluateRefinedSoftAM(net, dataset, cfg)
% Evaluate SoftAM with refinement applied after pose averaging.

numScenes = numel(dataset);

rawLosses = nan(numScenes, 1);
refinedLosses = nan(numScenes, 1);

rawRotationErrors = nan(numScenes, 1);
refinedRotationErrors = nan(numScenes, 1);

rawTranslationErrors = nan(numScenes, 1);
refinedTranslationErrors = nan(numScenes, 1);

entropies = nan(numScenes, 1);

rawSuccess = false(numScenes, 1);
refinedSuccess = false(numScenes, 1);

refinementApplied = false(numScenes, 1);

% Preserve caller RNG state
previousRng = rng;
cleanup = onCleanup(@() rng(previousRng));

startTime = tic;

for i = 1:numScenes

    sample = dataset(i);
    scene = sample.scene;

    if sample.numHypotheses == 0
        continue;
    end

    %% SoftAM pose averaging

    [averagedHypothesis, probabilities] = ...
        selectSoftAMPose( ...
            net, sample.hypotheses, scene, cfg);

    %% Evaluate initial averaged pose

    [rawRotationErrors(i), ...
     rawTranslationErrors(i), ...
     rawLosses(i)] = poseError( ...
        averagedHypothesis.R, ...
        averagedHypothesis.t, ...
        scene.R, scene.t);

    rawSuccess(i) = ...
        rawRotationErrors(i) < cfg.rotationThreshold && ...
        rawTranslationErrors(i) < cfg.translationThreshold;

    %% Entropy before refinement

    entropies(i) = -sum( ...
        probabilities .* log(max(probabilities, eps)));

    %% Refine averaged pose

    rng(cfg.seed + 6000 + i);

    numInliers = sum( ...
        averagedHypothesis.errors < cfg.inlierThreshold);

    refinementApplied(i) = numInliers >= 50;

    refinedHypothesis = refinePose( ...
        averagedHypothesis, scene, cfg);

    %% Evaluate refined pose

    [refinedRotationErrors(i), ...
     refinedTranslationErrors(i), ...
     refinedLosses(i)] = poseError( ...
        refinedHypothesis.R, ...
        refinedHypothesis.t, ...
        scene.R, scene.t);

    refinedSuccess(i) = ...
        refinedRotationErrors(i) < cfg.rotationThreshold && ...
        refinedTranslationErrors(i) < cfg.translationThreshold;

end

%% Store per-scene results

metrics.rawLosses = rawLosses;
metrics.refinedLosses = refinedLosses;

metrics.rawRotationErrors = rawRotationErrors;
metrics.refinedRotationErrors = refinedRotationErrors;

metrics.rawTranslationErrors = rawTranslationErrors;
metrics.refinedTranslationErrors = refinedTranslationErrors;

metrics.rawSuccess = rawSuccess;
metrics.refinedSuccess = refinedSuccess;

metrics.entropies = entropies;
metrics.refinementApplied = refinementApplied;

%% Aggregate metrics

metrics.meanRawLoss = mean(rawLosses, 'omitnan');
metrics.meanRefinedLoss = mean(refinedLosses, 'omitnan');

metrics.meanRawRotationError = ...
    mean(rawRotationErrors, 'omitnan');

metrics.meanRefinedRotationError = ...
    mean(refinedRotationErrors, 'omitnan');

metrics.meanRawTranslationError = ...
    mean(rawTranslationErrors, 'omitnan');

metrics.meanRefinedTranslationError = ...
    mean(refinedTranslationErrors, 'omitnan');

metrics.rawSuccessRate = mean(rawSuccess);
metrics.refinedSuccessRate = mean(refinedSuccess);

metrics.meanEntropy = mean(entropies, 'omitnan');

metrics.numRefined = sum(refinementApplied);
metrics.elapsedTime = toc(startTime);

end