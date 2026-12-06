
function metrics = evaluateDSAC(net, dataset, cfg)

    %% Initialize Metrics

    numScenes = numel(dataset);

    expectedLosses = nan(numScenes, 1);
    entropies = nan(numScenes, 1);

    selectedLosses = nan(numScenes, 1);
    selectedSuccess = nan(numScenes, 1);

    expectedSuccess = nan(numScenes, 1);

    ransacLosses = nan(numScenes, 1);
    ransacSuccess = nan(numScenes, 1);

    oracleLosses = nan(numScenes, 1);
    uniformLosses = nan(numScenes, 1);

    %% Evaluate Each Scene

    for i = 1:numScenes

        sample = dataset(i);

        if sample.numHypotheses == 0
            continue;
        end

        %% Prepare Features

        features = preprocessErrors( ...
            sample.reprojectionErrors, cfg);

        dlX = dlarray(features, 'CB');

        %% Predict Scores

        scores = double(extractdata( ...
            predict(net, dlX)));

        scores = scores / cfg.dsacTemperature;

        %% Softmax Probabilities

        probabilities = exp(scores - max(scores));

        probabilities = ...
            probabilities / sum(probabilities);

        %% Expected Pose Loss

        expectedLosses(i) = sum( ...
            probabilities .* sample.poseLosses);

        %% Entropy

        entropies(i) = -sum(probabilities .* ...
            log(max(probabilities, eps)));

        %% Expected Localization Success

        expectedSuccess(i) = sum( ...
            probabilities .* ...
            double(sample.successfulHypotheses));

        %% Deterministic Learned Selection

        [~, selectedIdx] = max(scores);

        selectedLosses(i) = ...
            sample.poseLosses(selectedIdx);

        selectedSuccess(i) = ...
            sample.successfulHypotheses(selectedIdx);

        %% Classical RANSAC

        [~, ransacIdx] = max(sample.inlierScores);

        ransacLosses(i) = ...
            sample.poseLosses(ransacIdx);

        ransacSuccess(i) = ...
            sample.successfulHypotheses(ransacIdx);

        %% Oracle Selection

        oracleLosses(i) = min(sample.poseLosses);

        %% Uniform Random Selection

        uniformLosses(i) = mean(sample.poseLosses);

    end

    %% Store Per-Scene Results

    metrics.expectedLosses = expectedLosses;
    metrics.entropies = entropies;

    metrics.selectedLosses = selectedLosses;
    metrics.selectedSuccess = selectedSuccess;

    metrics.expectedSuccess = expectedSuccess;

    metrics.ransacLosses = ransacLosses;
    metrics.ransacSuccess = ransacSuccess;

    metrics.oracleLosses = oracleLosses;
    metrics.uniformLosses = uniformLosses;

    metrics.numEmptyScenes = ...
        sum([dataset.numHypotheses] == 0);

    %% Aggregate Metrics

    metrics.meanExpectedLoss = ...
        mean(expectedLosses, 'omitnan');

    metrics.meanEntropy = ...
        mean(entropies, 'omitnan');

    metrics.meanSelectedLoss = ...
        mean(selectedLosses, 'omitnan');

    metrics.meanExpectedSuccess = ...
        mean(expectedSuccess, 'omitnan');

    metrics.selectedSuccessRate = ...
        mean(selectedSuccess, 'omitnan');

    metrics.meanRansacLoss = ...
        mean(ransacLosses, 'omitnan');

    metrics.ransacSuccessRate = ...
        mean(ransacSuccess, 'omitnan');

    metrics.meanOracleLoss = ...
        mean(oracleLosses, 'omitnan');

    metrics.meanUniformLoss = ...
        mean(uniformLosses, 'omitnan');

end
