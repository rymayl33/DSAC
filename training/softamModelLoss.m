
function [loss, gradients, entropy] = ...
    softamModelLoss(net, dlX, poseVectors, ...
    Rgt, tgt, cfg)

%% Predict Hypothesis Scores

scores = forward(net, dlX);

scores = scores / cfg.softamTemperature;

%% Remove Dimension Labels

scores = stripdims(scores);

%% Numerically Stable Softmax

shiftedScores = scores - max(scores, [], 2);

expScores = exp(shiftedScores);

probabilities = expScores ./ sum(expScores, 2);

%% Weighted Pose Average

dlPoseVectors = dlarray(single(poseVectors));

averagedPose = dlPoseVectors * probabilities';

%% Evaluate Numerical Pose Loss and Gradient

numericPose = double(extractdata(averagedPose));

[loss, poseGradient] = softamPoseGradient( ...
    numericPose, Rgt, tgt, cfg);

%% Propagate Pose Gradient

dlPoseGradient = dlarray(single(poseGradient));

surrogateLoss = sum( ...
    averagedPose .* dlPoseGradient, 'all');

gradients = dlgradient( ...
    surrogateLoss, net.Learnables);

%% Calculate Entropy

entropy = -sum(probabilities .* ...
    log(probabilities + 1e-12), 'all');

end
