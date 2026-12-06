
function [X, Y] = prepareScoringData(dataset, cfg)

%% Count Hypotheses

totalHypotheses = sum([dataset.numHypotheses]);

%% Preallocate Arrays

X = zeros(cfg.numPoints, ...
    totalHypotheses, 'single');

Y = zeros(1, totalHypotheses, 'single');

currentIndex = 1;

%% Process Each Scene

for i = 1:numel(dataset)

    H = dataset(i).numHypotheses;

    if H == 0
        continue;
    end

    indices = currentIndex:currentIndex + H - 1;

    %% Prepare Input Features

    features = preprocessErrors( ...
        dataset(i).reprojectionErrors, cfg);

    %% Prepare Target Scores

    poseLosses = dataset(i).poseLosses;

    assert(all(isfinite(poseLosses)), ...
        'Nonfinite pose losses detected.');

    assert(all(poseLosses >= 0), ...
        'Negative pose losses detected.');


    switch cfg.scoreTargetMode

        case 'log'

            targetScores = -cfg.scoreBeta * ...
                log1p(poseLosses);

        case 'linear'

            targetScores = -cfg.scoreBeta * ...
                poseLosses;

        otherwise

            error('Unknown score target mode: %s', ...
                cfg.scoreTargetMode);

    end

    %% Store Data

    X(:, indices) = features;

    Y(:, indices) = single(targetScores);

    currentIndex = currentIndex + H;

end

%% Verify Dataset

assert(all(isfinite(X(:))), ...
    'Nonfinite input features detected.');

assert(all(isfinite(Y(:))), ...
    'Nonfinite target scores detected.');

fprintf('Prepared %d hypotheses.\n', ...
    totalHypotheses);

fprintf('Input dimensions: %d x %d\n', ...
    size(X, 1), size(X, 2));

fprintf('Target dimensions: %d x %d\n', ...
    size(Y, 1), size(Y, 2));

fprintf('Target score range: %.4f to %.4f\n', ...
    min(Y(:)), max(Y(:)));

end
