
function [bestNet, history] = pretrainScoringNetwork( ...
    net, XTrain, YTrain, XVal, YVal, cfg)

    %% Training Settings

    numEpochs = cfg.pretrainEpochs;
    batchSize = cfg.pretrainBatchSize;
    learningRate = cfg.pretrainLearningRate;

    numTrain = size(XTrain, 2);
    numVal = size(XVal, 2);

    %% Initialize Adam

    trailingAvg = [];
    trailingAvgSq = [];

    iteration = 0;

    %% Initialize History

    history.trainLoss = zeros(numEpochs, 1);
    history.valLoss = zeros(numEpochs, 1);

    bestValLoss = Inf;
    bestNet = net;
    bestEpoch = 0;

    startTime = tic;

    %% Training Loop

    for epoch = 1:numEpochs

        % Shuffle training hypotheses
        shuffledIndices = randperm(numTrain);

        totalTrainLoss = 0;

        %% Mini-batch Training

        for startIdx = 1:batchSize:numTrain

            endIdx = min( ...
                startIdx + batchSize - 1, numTrain);

            batchIndices = shuffledIndices( ...
                startIdx:endIdx);

            dlX = dlarray( ...
                XTrain(:, batchIndices), 'CB');

            dlY = dlarray( ...
                YTrain(:, batchIndices), 'CB');

            %% Calculate Loss and Gradients

            [loss, gradients] = dlfeval( ...
                @modelLoss, net, dlX, dlY);

            %% Update Network

            iteration = iteration + 1;

            [net, trailingAvg, trailingAvgSq] = ...
                adamupdate( ...
                    net, gradients, ...
                    trailingAvg, trailingAvgSq, ...
                    iteration, learningRate);

            %% Accumulate Training Loss

            batchLoss = double(extractdata(loss));

            totalTrainLoss = totalTrainLoss + ...
                batchLoss * numel(batchIndices);

        end

        trainLoss = totalTrainLoss / numTrain;

        %% Validation

        totalValLoss = 0;

        for startIdx = 1:batchSize:numVal

            endIdx = min( ...
                startIdx + batchSize - 1, numVal);

            batchIndices = startIdx:endIdx;

            dlX = dlarray( ...
                XVal(:, batchIndices), 'CB');

            dlY = dlarray( ...
                YVal(:, batchIndices), 'CB');

            predictions = predict(net, dlX);

            loss = mean( ...
                abs(predictions - dlY), 'all');

            batchLoss = double(extractdata(loss));

            totalValLoss = totalValLoss + ...
                batchLoss * numel(batchIndices);

        end

        valLoss = totalValLoss / numVal;

        %% Store Training History

        history.trainLoss(epoch) = trainLoss;
        history.valLoss(epoch) = valLoss;

        %% Save Best Network

        if valLoss < bestValLoss

            bestValLoss = valLoss;
            bestNet = net;
            bestEpoch = epoch;

        end

        %% Display Progress

        fprintf(['Epoch %3d/%3d | ' ...
                 'Train Loss: %.6f | ' ...
                 'Val Loss: %.6f | ' ...
                 'Time: %.2f s\n'], ...
            epoch, numEpochs, ...
            trainLoss, valLoss, toc(startTime));

    end

    %% Final Summary

    history.bestEpoch = bestEpoch;
    history.bestValLoss = bestValLoss;

    history.trainingTime = toc(startTime);

    fprintf('\n========== Pretraining Summary ==========\n');

    fprintf('Best epoch: %d\n', bestEpoch);

    fprintf('Best validation loss: %.6f\n', ...
        bestValLoss);

    fprintf('Total training time: %.2f seconds\n', ...
        history.trainingTime);

end


%% Custom Loss Function

function [loss, gradients] = modelLoss(net, dlX, dlY)

    predictions = forward(net, dlX);

    % L1 regression loss
    loss = mean(abs(predictions - dlY), 'all');

    % Automatic differentiation
    gradients = dlgradient(loss, net.Learnables);

end
