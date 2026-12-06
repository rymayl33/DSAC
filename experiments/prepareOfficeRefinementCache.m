clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

cfg = officeConfig();

%% Paths

datasetDir = fullfile( ...
    projectRoot, 'data', 'processed', 'office');

outputDir = fullfile(datasetDir, 'refined');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

%% Configuration

processTrain = false;
processVal = false;
processTest = true;

overwriteExisting = false;

splitNames = {'train', 'val', 'test'};

enabledSplits = [
    processTrain
    processVal
    processTest
];

splitSeeds = [
    cfg.seed + 3000
    cfg.seed + 4000
    cfg.seed + 5000
];

summary = struct([]);

totalStartTime = tic;

%% Process selected splits

for s = 1:numel(splitNames)

    if ~enabledSplits(s)
        continue;
    end

    splitName = splitNames{s};

    variableName = [splitName, 'Dataset'];

    inputPath = fullfile( ...
        datasetDir, [variableName, '.mat']);

    outputPath = fullfile( ...
        outputDir, [variableName, '.mat']);

    fprintf('\n========================================\n');
    fprintf('Processing Office %s split\n', splitName);
    fprintf('========================================\n');

    %% Load or generate cache

    if isfile(outputPath) && ~overwriteExisting

        fprintf('Existing cache found. Loading:\n%s\n', ...
            outputPath);

        data = load(outputPath);

        dataset = data.(variableName);
        stats = data.stats;

    else

        data = load(inputPath);

        dataset = data.(variableName);

        fprintf('Loaded %d scenes.\n', numel(dataset));

        [dataset, stats] = cacheRefinedHypotheses( ...
            dataset, cfg, splitSeeds(s));

        % Preserve original dataset variable names
        % and metadata.

        data.(variableName) = dataset;
        data.stats = stats;
        data.refinementSeed = splitSeeds(s);
        data.refinementCfg = cfg;

        save(outputPath, '-struct', 'data', '-v7.3');

        fprintf('\nRefinement cache saved to:\n%s\n', ...
            outputPath);

    end

    %% Collect hypothesis statistics

    originalLosses = [];
    refinedLosses = [];

    originalSuccess = false(1, 0);
    refinedSuccess = false(1, 0);

    refinementApplied = false(1, 0);

    originalOracleLosses = zeros(numel(dataset), 1);
    refinedOracleLosses = zeros(numel(dataset), 1);

    for i = 1:numel(dataset)

        sample = dataset(i);

        originalLosses = [
            originalLosses, sample.poseLosses
        ];

        refinedLosses = [
            refinedLosses, sample.refinedPoseLosses
        ];

        originalSuccess = [
            originalSuccess, ...
            logical(sample.successfulHypotheses)
        ];

        refinedSuccess = [
            refinedSuccess, ...
            logical(sample.refinedSuccessfulHypotheses)
        ];

        refinementApplied = [
            refinementApplied, ...
            logical(sample.refinementApplied)
        ];

        originalOracleLosses(i) = ...
            min(sample.poseLosses);

        refinedOracleLosses(i) = ...
            min(sample.refinedPoseLosses);

    end

    idx = logical(refinementApplied);

    %% Overall statistics

    fprintf('\n========== %s Split Results ==========\n', ...
        upper(splitName));

    fprintf('Original mean pose loss: %.4f\n', ...
        mean(originalLosses));

    fprintf('Refined mean pose loss: %.4f\n', ...
        mean(refinedLosses));

    fprintf('Original success: %.2f%%\n', ...
        100 * mean(originalSuccess));

    fprintf('Refined success: %.2f%%\n', ...
        100 * mean(refinedSuccess));

    fprintf('Original oracle loss: %.4f\n', ...
        mean(originalOracleLosses));

    fprintf('Refined oracle loss: %.4f\n', ...
        mean(refinedOracleLosses));

    %% Refined subset statistics

    if any(idx)

        fprintf('\n========== Refined Subset ==========\n');

        fprintf('Original mean loss: %.4f\n', ...
            mean(originalLosses(idx)));

        fprintf('Refined mean loss: %.4f\n', ...
            mean(refinedLosses(idx)));

        fprintf('Original success: %.2f%%\n', ...
            100 * mean(originalSuccess(idx)));

        fprintf('Refined success: %.2f%%\n', ...
            100 * mean(refinedSuccess(idx)));

        fprintf('Hypotheses improved: %.2f%%\n', ...
            100 * mean( ...
                refinedLosses(idx) < originalLosses(idx)));

        fprintf('Hypotheses worsened: %.2f%%\n', ...
            100 * mean( ...
                refinedLosses(idx) > originalLosses(idx)));

    end

    %% Store split summary

    entry.split = splitName;

    entry.numScenes = numel(dataset);
    entry.numHypotheses = numel(originalLosses);

    entry.numRefined = stats.numRefined;
    entry.numSkipped = stats.numSkipped;
    entry.numFailed = stats.numFailed;

    entry.originalMeanLoss = mean(originalLosses);
    entry.refinedMeanLoss = mean(refinedLosses);

    entry.originalSuccess = mean(originalSuccess);
    entry.refinedSuccess = mean(refinedSuccess);

    entry.originalOracleLoss = ...
        mean(originalOracleLosses);

    entry.refinedOracleLoss = ...
        mean(refinedOracleLosses);

    entry.elapsedTime = stats.elapsedTime;

    if any(idx)

        entry.subsetOriginalLoss = ...
            mean(originalLosses(idx));

        entry.subsetRefinedLoss = ...
            mean(refinedLosses(idx));

        entry.subsetOriginalSuccess = ...
            mean(originalSuccess(idx));

        entry.subsetRefinedSuccess = ...
            mean(refinedSuccess(idx));

        entry.subsetImproved = mean( ...
            refinedLosses(idx) < originalLosses(idx));

    else

        entry.subsetOriginalLoss = NaN;
        entry.subsetRefinedLoss = NaN;

        entry.subsetOriginalSuccess = NaN;
        entry.subsetRefinedSuccess = NaN;

        entry.subsetImproved = NaN;

    end

    summary = [summary; entry];

    %% Clear split data before loading next split

    clear data dataset sample;

end

%% Final summary

fprintf('\n========== Complete Refinement Summary ==========\n');

summaryTable = struct2table(summary);

disp(summaryTable);

fprintf('Total execution time: %.2f minutes\n', ...
    toc(totalStartTime) / 60);

%% Save summary

save(fullfile(outputDir, 'refinement_summary.mat'), ...
    'summary', 'summaryTable', 'cfg');

fprintf('\nOffice refinement caching complete.\n');