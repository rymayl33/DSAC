
function [bestNet, history] = trainSoftAMNetwork( ...
    net, trainDataset, valDataset, cfg)

    %% Training Settings

    numEpochs = cfg.softamEpochs;
    learningRate = cfg.softamLearningRate;

    numScenes = numel(trainDataset);

    %% Preprocess Training Scenes

    fprintf('\nPreprocessing SoftAM training scenes...\n');

    trainFeatures = cell(numScenes, 1);
    trainPoseVectors = cell(numScenes, 1);

    for i = 1:numScenes

        sample = trainDataset(i);

        H = sample.numHypotheses;

        trainFeatures{i} = preprocessErrors( ...
            sample.reprojectionErrors, cfg);

        poseVectors = zeros(6, H);

        for j = 1:H

            poseVectors(:, j) = poseToVector( ...
                sample.hypotheses(j).R, ...
                sample.hypotheses(j).t);

        end

        trainPoseVectors{i} = poseVectors;

    end

    %% Initialize Adam

    trailingAvg = [];
    trailingAvgSq = [];

    iteration = 0;

    %% Initialize History

    history.trainLoss = zeros(numEpochs, 1);
    history.valLoss = zeros(numEpochs, 1);

    history.trainEntropy = zeros(numEpochs, 1);
    history.valEntropy = zeros(numEpochs, 1);

    history.valSuccess = zeros(numEpochs, 1);

    %% Evaluate Initial Network

    initialMetrics = evaluateSoftAM( ...
        net, valDataset, cfg);

    bestValLoss = initialMetrics.meanPoseLoss;

    bestNet = net;
    bestEpoch = 0;

    history.initialMetrics = initialMetrics;

    fprintf('\nInitial validation loss: %.4f\n', ...
        bestValLoss);

    fprintf('Initial validation entropy: %.4f\n', ...
        initialMetrics.meanEntropy);

    startTime = tic;

    %% Training Loop

    for epoch = 1:numEpochs

        shuffledScenes = randperm(numScenes);

        totalLoss = 0;
        totalEntropy = 0;

        processedScenes = 0;

        %% Train on Individual Scenes

        for j = 1:numScenes

            sceneIdx = shuffledScenes(j);

            sample = trainDataset(sceneIdx);

            if sample.numHypotheses == 0
                continue;
            end

            %% Prepare Input

            dlX = dlarray( ...
                trainFeatures{sceneIdx}, 'CB');

            poseVectors = trainPoseVectors{sceneIdx};

            Rgt = sample.scene.R;
            tgt = sample.scene.t;

            %% Calculate SoftAM Loss and Gradients

            [loss, gradients, entropy] = dlfeval( ...
                @softamModelLoss, ...
                net, dlX, poseVectors, ...
                Rgt, tgt, cfg);

            assert(isfinite(loss), ...
                'Nonfinite SoftAM loss detected.');

            %% Verify Gradients

            for k = 1:height(gradients)

                gradientValues = extractdata( ...
                    gradients.Value{k});

                assert(all(isfinite(gradientValues(:))), ...
                    'Nonfinite network gradient.');

            end

            %% Update Network

            iteration = iteration + 1;

            [net, trailingAvg, trailingAvgSq] = ...
                adamupdate( ...
                    net, gradients, ...
                    trailingAvg, trailingAvgSq, ...
                    iteration, learningRate);

            %% Accumulate Statistics

            totalLoss = totalLoss + loss;

            totalEntropy = totalEntropy + ...
                double(extractdata(entropy));

            processedScenes = processedScenes + 1;

        end

        assert(processedScenes > 0, ...
            'No valid training scenes.');

        %% Training Metrics

        trainLoss = totalLoss / processedScenes;

        trainEntropy = ...
            totalEntropy / processedScenes;

        %% Validation

        valMetrics = evaluateSoftAM( ...
            net, valDataset, cfg);

        valLoss = valMetrics.meanPoseLoss;
        valEntropy = valMetrics.meanEntropy;

        %% Store History

        history.trainLoss(epoch) = trainLoss;
        history.valLoss(epoch) = valLoss;

        history.trainEntropy(epoch) = trainEntropy;
        history.valEntropy(epoch) = valEntropy;

        history.valSuccess(epoch) = ...
            valMetrics.successRate;

        %% Retain Best Model

        if valLoss < bestValLoss

            bestValLoss = valLoss;
            bestNet = net;
            bestEpoch = epoch;

        end

        %% Display Progress

        fprintf(['Epoch %3d/%3d | ' ...
                 'Train Loss: %.4f | ' ...
                 'Val Loss: %.4f | ' ...
                 'Val Entropy: %.4f | ' ...
                 'Success: %.2f%% | ' ...
                 'Time: %.2f s\n'], ...
            epoch, numEpochs, ...
            trainLoss, valLoss, valEntropy, ...
            100 * valMetrics.successRate, ...
            toc(startTime));

    end

    %% Final Summary

    history.bestEpoch = bestEpoch;
    history.bestValLoss = bestValLoss;

    history.trainingTime = toc(startTime);

    fprintf('\n========== SoftAM Training Summary ==========\n');

    fprintf('Best epoch: %d\n', bestEpoch);

    fprintf('Best validation pose loss: %.4f\n', ...
        bestValLoss);

    fprintf('Total training time: %.2f seconds\n', ...
        history.trainingTime);

end
