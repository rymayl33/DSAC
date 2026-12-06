
function [averagedHypothesis, probabilities, scores] = ...
    selectSoftAMPose(net, hypotheses, scene, cfg)

%% Verify Hypothesis Pool

H = numel(hypotheses);

assert(H > 0, ...
    'Cannot average an empty hypothesis pool.');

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

scores = scores / cfg.softamTemperature;

%% Calculate Softmax Probabilities

probabilities = exp(scores - max(scores));

probabilities = probabilities / ...
    sum(probabilities);

%% Calculate Weighted Average Pose

averagedHypothesis = averageHypotheses( ...
    hypotheses, probabilities);

%% Calculate Reprojection Errors

averagedHypothesis.errors = ...
    reprojectionErrors( ...
    scene.worldPoints, ...
    scene.imagePoints, ...
    scene.K, ...
    averagedHypothesis.R, ...
    averagedHypothesis.t);

end
