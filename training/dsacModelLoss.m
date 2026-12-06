
function [loss, gradients, entropy] = ...
    dsacModelLoss(net, dlX, dlPoseLosses, cfg)

%% Predict Hypothesis Scores

scores = forward(net, dlX);

%% Temperature Scaling

scores = scores / cfg.dsacTemperature;

%% Numerically Stable Softmax

shiftedScores = scores - max(scores, [], 2);

expScores = exp(shiftedScores);

probabilities = expScores ./ sum(expScores, 2);

%% DSAC Expected Pose Loss

loss = sum(probabilities .* dlPoseLosses, 'all');

%% Hypothesis Selection Entropy

entropy = -sum(probabilities .* ...
    log(probabilities + 1e-12), 'all');

%% Differentiate Expected Loss

gradients = dlgradient(loss, net.Learnables);

end
