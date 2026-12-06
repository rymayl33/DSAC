
function [averagedHypothesis, poseVectors] = ...
    averageHypotheses(hypotheses, probabilities)

%% Verify Inputs

H = numel(hypotheses);

assert(H > 0, ...
    'Hypothesis pool cannot be empty.');

assert(numel(probabilities) == H, ...
    'Incorrect number of probabilities.');

probabilities = double(probabilities(:));

assert(all(isfinite(probabilities)), ...
    'Nonfinite probabilities detected.');

assert(all(probabilities >= 0), ...
    'Negative probabilities detected.');

assert(sum(probabilities) > 0, ...
    'Probability sum must be positive.');

%% Normalize Probabilities

probabilities = probabilities / ...
    sum(probabilities);

%% Convert Hypotheses to Pose Vectors

poseVectors = zeros(6, H);

for i = 1:H

    poseVectors(:, i) = poseToVector( ...
        hypotheses(i).R, ...
        hypotheses(i).t);

end

%% Weighted Pose Average

averagedPose = poseVectors * probabilities;

%% Convert Back to Camera Pose

[R, t] = vectorToPose(averagedPose);

%% Store Averaged Hypothesis

averagedHypothesis.R = R;
averagedHypothesis.t = t;

averagedHypothesis.errors = [];
averagedHypothesis.sampleIndices = [];

end
