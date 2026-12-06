
function [selectedHypothesis, probabilities, ...
    selectedIdx, scores] = ...
    selectDSACHypothesis(net, hypotheses, cfg)

%% Verify Hypothesis Pool

H = numel(hypotheses);

assert(H > 0, ...
    'Cannot select from an empty hypothesis pool.');

%% Collect Reprojection Errors

errors = zeros(cfg.numPoints, H);

for i = 1:H

    errors(:, i) = hypotheses(i).errors(:);

end

%% Prepare Network Input

features = preprocessErrors(errors, cfg);

dlX = dlarray(features, 'CB');

%% Predict Scores

scores = double(extractdata( ...
    predict(net, dlX)));

scores = scores / cfg.dsacTemperature;

%% Softmax Probabilities

probabilities = exp(scores - max(scores));

probabilities = ...
    probabilities / sum(probabilities);

%% Sample Hypothesis

cumulativeProbabilities = cumsum(probabilities);

cumulativeProbabilities(end) = 1;

selectedIdx = find( ...
    rand() < cumulativeProbabilities, 1, 'first');

%% Return Selected Pose

selectedHypothesis = hypotheses(selectedIdx);

end
