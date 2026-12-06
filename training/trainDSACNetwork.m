
function [bestNet, history] = trainDSACNetwork( ...
    net, trainDataset, valDataset, cfg)

    %% Training Settings

    numEpochs = cfg.dsacEpochs;
    learningRate = cfg.dsacLearningRate;

    numScenes = numel(trainDataset);

    %% Preprocess Training Features

    fprintf('\nPreprocessing training scenes...\n');

    trainFeatures = cell(numScenes, 1);
    trainPoseLosses = cell(numScenes, 1);

    for i = 1:numScenes

        trainFeatures{i} = preprocessErrors( ...
            trainDataset(i).reprojectionErrors, cfg);

        losses = trainDataset(i).poseLosses;

        assert(all(isfinite(losses)), ...
            'Nonfinite pose losses detected.');

        trainPoseLosses{i} = single(losses);

    end

    %% Initialize Adam

    trailingAvg = [];
    trailingAvgSq = [];

    iteration = 0;

    %% Initialize Training History

    history.trainLoss = zeros(numEpochs, 1);
    history.valLoss = zeros(numEpochs, 1);

    history.trainEntropy = zeros(numEpochs, 1);
    history.valEntropy = zeros(numEpochs, 1);

    history.valExpectedSuccess = zeros(numEpochs, 1);

    %% Evaluate Pretrained Initialization

    initialMetrics = evaluateDSAC( ...
        net, valDataset, cfg);

    bestValLoss = initialMetrics.meanExpectedLoss;

    bestNet = net;
    bestEpoch = 0;

    history.initialMetrics = initialMetrics;

    fprintf('\nInitial expected validation loss: %.4f\n', ...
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

            if trainDataset(sceneIdx).numHypotheses == 0
                continue;
            end

            %% Prepare Scene Batch

            dlX = dlarray( ...
                trainFeatures{sceneIdx}, 'CB');

            dlPoseLosses = dlarray( ...
                trainPoseLosses{sceneIdx}, 'CB');

            %% Calculate DSAC Loss and Gradients

            [loss, gradients, entropy] = dlfeval( ...
                @dsacModelLoss, ...
                net, dlX, dlPoseLosses, cfg);

            lossValue = double(extractdata(loss));

            assert(isfinite(lossValue), ...
                'Nonfinite DSAC loss detected.');

            %% Update Network

            iteration = iteration + 1;

            [net, trailingAvg, trailingAvgSq] = ...
                adamupdate( ...
                    net, gradients, ...
                    trailingAvg, trailingAvgSq, ...
                    iteration, learningRate);

            %% Accumulate Statistics

            totalLoss = totalLoss + lossValue;

            totalEntropy = totalEntropy + ...
                double(extractdata(entropy));

            processedScenes = processedScenes + 1;

        end

        assert(processedScenes > 0, ...
            'No valid training scenes.');

        %% Average Training Metrics

        trainLoss = totalLoss / processedScenes;

        trainEntropy = ...
            totalEntropy / processedScenes;

        %% Validation

        valMetrics = evaluateDSAC( ...
            net, valDataset, cfg);

        valLoss = valMetrics.meanExpectedLoss;
        valEntropy = valMetrics.meanEntropy;

        %% Store History

        history.trainLoss(epoch) = trainLoss;
        history.valLoss(epoch) = valLoss;

        history.trainEntropy(epoch) = trainEntropy;
        history.valEntropy(epoch) = valEntropy;

        history.valExpectedSuccess(epoch) = ...
            valMetrics.meanExpectedSuccess;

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
                 'Expected Success: %.2f%% | ' ...
                 'Time: %.2f s\n'], ...
            epoch, numEpochs, ...
            trainLoss, valLoss, valEntropy, ...
            100 * valMetrics.meanExpectedSuccess, ...
            toc(startTime));

    end

    %% Final Training Summary

    history.bestEpoch = bestEpoch;
    history.bestValLoss = bestValLoss;

    history.trainingTime = toc(startTime);

    fprintf('\n========== DSAC Training Summary ==========\n');

    fprintf('Best epoch: %d\n', bestEpoch);

    fprintf('Best validation expected loss: %.4f\n', ...
        bestValLoss);

    fprintf('Total training time: %.2f seconds\n', ...
        history.trainingTime);

end
