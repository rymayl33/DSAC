
clear;
clc;
close all;

%% Configuration

projectRoot = fileparts(fileparts(mfilename('fullpath')));

addpath(genpath(projectRoot));

cfg = config();

rng(cfg.seed);

%% Load Validation Dataset

dataDir = fullfile( ...
    projectRoot, 'data', 'processed', 'office');

load(fullfile(dataDir, 'valDataset.mat'), ...
    'valDataset');

%% Load Pretrained Network

checkpointDir = fullfile( ...
    projectRoot, 'results', 'checkpoints', 'office');

checkpoint = load(fullfile( ...
    checkpointDir, 'componentwise_best.mat'), ...
    'net');

net = checkpoint.net;

%% Select First Validation Scene

sample = valDataset(1);

scene = sample.scene;

hypotheses = sample.hypotheses;

H = numel(hypotheses);

%% Test 1: Pose Conversion

fprintf('\n========== Pose Conversion Test ==========\n');

originalPose = hypotheses(1);

poseVector = poseToVector( ...
    originalPose.R, originalPose.t);

[R, t] = vectorToPose(poseVector);

rotationDifference = norm( ...
    R - originalPose.R, 'fro');

translationDifference = norm( ...
    t - originalPose.t);

fprintf('Rotation reconstruction error: %.10f\n', ...
    rotationDifference);

fprintf('Translation reconstruction error: %.10f\n', ...
    translationDifference);

assert(rotationDifference < 1e-6, ...
    'Rotation conversion failed.');

assert(translationDifference < 1e-6, ...
    'Translation conversion failed.');

%% Test 2: One-Hot Probability Distribution

fprintf('\n========== One-Hot Averaging Test ==========\n');

probabilities = zeros(1, H);

selectedIdx = 10;

probabilities(selectedIdx) = 1;

averagedPose = averageHypotheses( ...
    hypotheses, probabilities);

rotationDifference = norm( ...
    averagedPose.R - ...
    hypotheses(selectedIdx).R, 'fro');

translationDifference = norm( ...
    averagedPose.t - ...
    hypotheses(selectedIdx).t);

fprintf('Rotation difference: %.10f\n', ...
    rotationDifference);

fprintf('Translation difference: %.10f\n', ...
    translationDifference);

assert(rotationDifference < 1e-6, ...
    'One-hot rotation averaging failed.');

assert(translationDifference < 1e-6, ...
    'One-hot translation averaging failed.');

%% Test 3: Uniform Averaging

fprintf('\n========== Uniform Averaging Test ==========\n');

uniformProbabilities = ones(1, H) / H;

uniformPose = averageHypotheses( ...
    hypotheses, uniformProbabilities);

[uniformRotError, uniformTransError, uniformLoss] = ...
    poseError( ...
        uniformPose.R, uniformPose.t, ...
        scene.R, scene.t);

fprintf('Rotation error: %.4f degrees\n', ...
    uniformRotError);

fprintf('Translation error: %.4f cm\n', ...
    100 * uniformTransError);

fprintf('Pose loss: %.4f\n', uniformLoss);

%% Test 4: Learned SoftAM Averaging

fprintf('\n========== Learned SoftAM Test ==========\n');

[softamPose, probabilities, scores] = ...
    selectSoftAMPose( ...
        net, hypotheses, scene, cfg);

[softamRotError, softamTransError, softamLoss] = ...
    poseError( ...
        softamPose.R, softamPose.t, ...
        scene.R, scene.t);

fprintf('Rotation error: %.4f degrees\n', ...
    softamRotError);

fprintf('Translation error: %.4f cm\n', ...
    100 * softamTransError);

fprintf('Pose loss: %.4f\n', softamLoss);

%% Verify Rotation Matrix

fprintf('\n========== Rotation Validity ==========\n');

orthogonalityError = norm( ...
    softamPose.R' * softamPose.R - eye(3), ...
    'fro');

rotationDeterminant = det(softamPose.R);

fprintf('Orthogonality error: %.10f\n', ...
    orthogonalityError);

fprintf('Rotation determinant: %.10f\n', ...
    rotationDeterminant);

assert(orthogonalityError < 1e-6, ...
    'Averaged rotation is not orthogonal.');

assert(abs(rotationDeterminant - 1) < 1e-6, ...
    'Averaged rotation determinant is invalid.');

%% Test 5: Compare Selection Methods

fprintf('\n========== First Scene Comparison ==========\n');

[~, ransacIdx] = max(sample.inlierScores);

ransacLoss = sample.poseLosses(ransacIdx);

[~, learnedIdx] = max(scores);

learnedLoss = sample.poseLosses(learnedIdx);

dsacExpectedLoss = sum( ...
    probabilities .* sample.poseLosses);

oracleLoss = min(sample.poseLosses);

fprintf('Uniform pose averaging: %.4f\n', ...
    uniformLoss);

fprintf('Classical RANSAC: %.4f\n', ...
    ransacLoss);

fprintf('Learned argmax: %.4f\n', ...
    learnedLoss);

fprintf('SoftAM: %.4f\n', ...
    softamLoss);

fprintf('DSAC expected loss: %.4f\n', ...
    dsacExpectedLoss);

fprintf('Oracle hypothesis: %.4f\n', ...
    oracleLoss);

%% Evaluate All Validation Scenes

fprintf('\n========== Validation Evaluation ==========\n');

numScenes = numel(valDataset);

softamLosses = zeros(numScenes, 1);
softamRotationErrors = zeros(numScenes, 1);
softamTranslationErrors = zeros(numScenes, 1);

softamSuccess = false(numScenes, 1);

dsacExpectedLosses = zeros(numScenes, 1);
ransacLosses = zeros(numScenes, 1);
learnedLosses = zeros(numScenes, 1);
entropies = zeros(numScenes, 1);

for i = 1:numScenes

    sample = valDataset(i);

    [pose, probabilities, scores] = ...
        selectSoftAMPose( ...
            net, sample.hypotheses, ...
            sample.scene, cfg);

    [rotError, transError, loss] = ...
        poseError( ...
            pose.R, pose.t, ...
            sample.scene.R, ...
            sample.scene.t);

    softamLosses(i) = loss;

    softamRotationErrors(i) = rotError;

    softamTranslationErrors(i) = transError;

    softamSuccess(i) = ...
        rotError < cfg.rotationThreshold && ...
        transError < cfg.translationThreshold;

    %% Expected Individual Hypothesis Loss

    dsacExpectedLosses(i) = sum( ...
        probabilities .* sample.poseLosses);

    %% Classical RANSAC

    [~, idx] = max(sample.inlierScores);

    ransacLosses(i) = sample.poseLosses(idx);

    %% Learned Argmax

    [~, idx] = max(scores);

    learnedLosses(i) = sample.poseLosses(idx);

    %% Entropy

    entropies(i) = -sum(probabilities .* ...
        log(max(probabilities, eps)));

    fprintf(['Scene %2d | SoftAM: %.4f | ' ...
             'DSAC Expected: %.4f | ' ...
             'RANSAC: %.4f\n'], ...
        i, softamLosses(i), ...
        dsacExpectedLosses(i), ...
        ransacLosses(i));

end

%% Validation Summary

fprintf('\n========== Validation Summary ==========\n');

fprintf('Mean SoftAM pose loss: %.4f\n', ...
    mean(softamLosses));

fprintf('Mean DSAC expected loss: %.4f\n', ...
    mean(dsacExpectedLosses));

fprintf('Mean classical RANSAC loss: %.4f\n', ...
    mean(ransacLosses));

fprintf('Mean learned argmax loss: %.4f\n', ...
    mean(learnedLosses));

fprintf('SoftAM localization success: %.2f%%\n', ...
    100 * mean(softamSuccess));

fprintf('Mean SoftAM rotation error: %.4f degrees\n', ...
    mean(softamRotationErrors));

fprintf('Mean SoftAM translation error: %.4f cm\n', ...
    100 * mean(softamTranslationErrors));

fprintf('Mean entropy: %.4f\n', ...
    mean(entropies));

%% Visualize Validation Comparison

figure;

bar([ransacLosses, ...
     learnedLosses, ...
     softamLosses, ...
     dsacExpectedLosses]);

xlabel('Validation Scene');
ylabel('Pose Loss');

title('Componentwise Hypothesis Selection Methods');

legend('Classical RANSAC', ...
       'Learned Argmax', ...
       'SoftAM', ...
       'DSAC Expected');

grid on;

%% Visualize First Scene Camera Centers

sample = valDataset(1);

scene = sample.scene;

[softamPose, probabilities] = ...
    selectSoftAMPose( ...
        net, sample.hypotheses, scene, cfg);

H = sample.numHypotheses;

cameraCenters = zeros(3, H);

for i = 1:H

    R = sample.hypotheses(i).R;
    t = sample.hypotheses(i).t;

    cameraCenters(:, i) = -R' * t;

end

softamCenter = -softamPose.R' * softamPose.t;

groundTruthCenter = -scene.R' * scene.t;

figure;

scatter3( ...
    cameraCenters(1, :), ...
    cameraCenters(2, :), ...
    cameraCenters(3, :), ...
    30, probabilities, 'filled');

hold on;

scatter3( ...
    groundTruthCenter(1), ...
    groundTruthCenter(2), ...
    groundTruthCenter(3), ...
    150, 'g', 'p', 'filled');

scatter3( ...
    softamCenter(1), ...
    softamCenter(2), ...
    softamCenter(3), ...
    150, 'r', 'd', 'filled');

xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');

title('SoftAM Camera Pose Averaging');

legend('Hypotheses', ...
       'Ground Truth', ...
       'SoftAM');

colorbar;

axis equal;
grid on;
view(3);

%% Save Results

resultsPath = fullfile( ...
    projectRoot, 'results', ...
    'softam_initial_validation.mat');

save(resultsPath, ...
    'softamLosses', ...
    'softamRotationErrors', ...
    'softamTranslationErrors', ...
    'softamSuccess', ...
    'dsacExpectedLosses', ...
    'ransacLosses', ...
    'learnedLosses', ...
    'entropies', 'cfg');

fprintf('\nSoftAM implementation test passed.\n');
