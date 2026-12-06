
function metrics = evaluateSoftAM(net, dataset, cfg)

    %% Initialize Metrics

    numScenes = numel(dataset);

    poseLosses = nan(numScenes, 1);
    rotationErrors = nan(numScenes, 1);
    translationErrors = nan(numScenes, 1);

    entropies = nan(numScenes, 1);
    success = false(numScenes, 1);

    expectedLosses = nan(numScenes, 1);
    argmaxLosses = nan(numScenes, 1);

    %% Evaluate Scenes

    for i = 1:numScenes

        sample = dataset(i);

        if sample.numHypotheses == 0
            continue;
        end

        %% SoftAM Pose Selection

        [pose, probabilities, scores] = ...
            selectSoftAMPose( ...
                net, sample.hypotheses, ...
                sample.scene, cfg);

        %% Calculate Pose Error

        [rotError, transError, loss] = ...
            poseError( ...
                pose.R, pose.t, ...
                sample.scene.R, sample.scene.t);

        poseLosses(i) = loss;

        rotationErrors(i) = rotError;
        translationErrors(i) = transError;

        %% Localization Success

        success(i) = ...
            rotError < cfg.rotationThreshold && ...
            transError < cfg.translationThreshold;

        %% Entropy

        entropies(i) = -sum(probabilities .* ...
            log(max(probabilities, eps)));

        %% Expected Individual Hypothesis Loss

        expectedLosses(i) = sum( ...
            probabilities .* sample.poseLosses);

        %% Learned Argmax Loss

        [~, idx] = max(scores);

        argmaxLosses(i) = sample.poseLosses(idx);

    end

    %% Store Per-Scene Results

    metrics.poseLosses = poseLosses;
    metrics.rotationErrors = rotationErrors;
    metrics.translationErrors = translationErrors;

    metrics.entropies = entropies;
    metrics.success = success;

    metrics.expectedLosses = expectedLosses;
    metrics.argmaxLosses = argmaxLosses;

    metrics.numEmptyScenes = ...
        sum([dataset.numHypotheses] == 0);

    %% Aggregate Results

    metrics.meanPoseLoss = ...
        mean(poseLosses, 'omitnan');

    metrics.meanRotationError = ...
        mean(rotationErrors, 'omitnan');

    metrics.meanTranslationError = ...
        mean(translationErrors, 'omitnan');

    metrics.meanEntropy = ...
        mean(entropies, 'omitnan');

    metrics.successRate = mean(success);

    metrics.meanExpectedLoss = ...
        mean(expectedLosses, 'omitnan');

    metrics.meanArgmaxLoss = ...
        mean(argmaxLosses, 'omitnan');

end
