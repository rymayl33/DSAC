
clear;
clc;
close all;

%% Configuration

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(genpath(projectRoot));

cfg = config();

rng(cfg.seed);

%% Load Dataset and Network

load(fullfile(projectRoot, ...
    'data', 'processed', 'office', 'valDataset.mat'), ...
    'valDataset');

checkpoint = load(fullfile(projectRoot, ...
    'results', 'checkpoints', 'office', ...
    'componentwise_best.mat'), 'net');

net = checkpoint.net;

%% Prepare First Validation Scene

sample = valDataset(1);

features = preprocessErrors( ...
    sample.reprojectionErrors, cfg);

dlX = dlarray(features, 'CB');

H = sample.numHypotheses;

poseVectors = zeros(6, H);

for i = 1:H

    poseVectors(:, i) = poseToVector( ...
        sample.hypotheses(i).R, ...
        sample.hypotheses(i).t);

end

%% Calculate SoftAM Gradient

[loss, gradients, entropy] = dlfeval( ...
    @softamModelLoss, ...
    net, dlX, poseVectors, ...
    sample.scene.R, sample.scene.t, cfg);

fprintf('\n========== SoftAM Gradient Test ==========\n');

fprintf('Pose loss: %.6f\n', loss);

fprintf('Entropy: %.6f\n', ...
    double(extractdata(entropy)));

%% Compare Against Numerical Inference

pose = selectSoftAMPose( ...
    net, sample.hypotheses, sample.scene, cfg);

[~, ~, referenceLoss] = poseError( ...
    pose.R, pose.t, ...
    sample.scene.R, sample.scene.t);

fprintf('Reference pose loss: %.6f\n', ...
    referenceLoss);

fprintf('Loss difference: %.8f\n', ...
    abs(loss - referenceLoss));

assert(abs(loss - referenceLoss) < 1e-3, ...
    'Training and inference losses disagree.');

%% Find Final Layer Weights

parameterRow = find( ...
    net.Learnables.Layer == "score" & ...
    net.Learnables.Parameter == "Weights", 1);

gradientValues = double(extractdata( ...
    gradients.Value{parameterRow}));

[~, parameterIndex] = max(abs(gradientValues(:)));

backpropGradient = gradientValues(parameterIndex);

%% Construct Parameter Perturbation

parameterValues = extractdata( ...
    net.Learnables.Value{parameterRow});

step = 1e-3;

perturbation = net.Learnables;

for i = 1:height(perturbation)

    perturbation.Value{i} = ...
        0 * net.Learnables.Value{i};

end

delta = zeros(size(parameterValues), ...
    'like', parameterValues);

delta(parameterIndex) = step;

perturbation.Value{parameterRow} = dlarray(delta);

%% Perturb Network Parameters

netPlus = dlupdate( ...
    @(w, d) w + d, net, perturbation);

netMinus = dlupdate( ...
    @(w, d) w - d, net, perturbation);

%% Evaluate Perturbed Networks

posePlus = selectSoftAMPose( ...
    netPlus, sample.hypotheses, sample.scene, cfg);

poseMinus = selectSoftAMPose( ...
    netMinus, sample.hypotheses, sample.scene, cfg);

[~, ~, lossPlus] = poseError( ...
    posePlus.R, posePlus.t, ...
    sample.scene.R, sample.scene.t);

[~, ~, lossMinus] = poseError( ...
    poseMinus.R, poseMinus.t, ...
    sample.scene.R, sample.scene.t);

%% Numerical Network Gradient

numericalGradient = ...
    (lossPlus - lossMinus) / (2 * step);

relativeError = abs( ...
    backpropGradient - numericalGradient) / ...
    max(abs(backpropGradient) + ...
        abs(numericalGradient), 1e-8);

fprintf('\nBackpropagated gradient: %.8f\n', ...
    backpropGradient);

fprintf('Numerical gradient: %.8f\n', ...
    numericalGradient);

fprintf('Relative gradient error: %.6f%%\n', ...
    100 * relativeError);

%% Verify Gradient Agreement

assert(relativeError < 0.05, ...
    'SoftAM gradient verification failed.');

fprintf('\nSoftAM gradient test passed.\n');
