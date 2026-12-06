clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

%% Smoke test settings

smokeTest = false;

if smokeTest

    numTrain = 3;
    numVal = 2;
    numTest = 2;

    outputDir = fullfile( ...
        projectRoot, 'data', 'processed', ...
        'office', 'smoke_test');

else

    numTrain = cfg.officeNumTrainFrames;
    numVal = cfg.officeNumValFrames;
    numTest = cfg.officeNumTestFrames;

    outputDir = fullfile( ...
        projectRoot, 'data', 'processed', 'office');

end

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

%% Random seeds

trainSeed = cfg.seed;
valSeed = cfg.seed + 1000;
testSeed = cfg.seed + 2000;

%% Sample frames

trainFrames = sampleOfficeFrames( ...
    cfg.officeTrainSeqs, numTrain, cfg, trainSeed);

valFrames = sampleOfficeFrames( ...
    cfg.officeValSeqs, numVal, cfg, valSeed);

testFrames = sampleOfficeFrames( ...
    cfg.officeTestSeqs, numTest, cfg, testSeed);

%% Verify sequence independence

assert(isempty(intersect( ...
    trainFrames(:,1), valFrames(:,1))));

assert(isempty(intersect( ...
    trainFrames(:,1), testFrames(:,1))));

assert(isempty(intersect( ...
    valFrames(:,1), testFrames(:,1))));

%% Generate training dataset

trainDataset = generateOfficeDataset( ...
    cfg, trainFrames, 'Training', trainSeed + 100);

save(fullfile(outputDir, 'trainDataset.mat'), ...
    'trainDataset', 'trainFrames', ...
    'cfg', 'trainSeed', '-v7.3');

%% Generate validation dataset

valDataset = generateOfficeDataset( ...
    cfg, valFrames, 'Validation', valSeed + 100);

save(fullfile(outputDir, 'valDataset.mat'), ...
    'valDataset', 'valFrames', ...
    'cfg', 'valSeed', '-v7.3');

%% Generate testing dataset

testDataset = generateOfficeDataset( ...
    cfg, testFrames, 'Testing', testSeed + 100);

save(fullfile(outputDir, 'testDataset.mat'), ...
    'testDataset', 'testFrames', ...
    'cfg', 'testSeed', '-v7.3');

%% Summary

fprintf('\n========== Office Dataset Preparation Complete ==========\n');

fprintf('Training scenes: %d\n', numel(trainDataset));
fprintf('Validation scenes: %d\n', numel(valDataset));
fprintf('Testing scenes: %d\n', numel(testDataset));

fprintf('\nDatasets saved to:\n%s\n', outputDir);