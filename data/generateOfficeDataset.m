function dataset = generateOfficeDataset(cfg, frames, splitName, seed)
% Generate Office dataset in the same format as synthetic datasets.

rng(seed);

numScenes = size(frames, 1);

dataset = struct([]);

numIncomplete = 0;
numEmpty = 0;
totalHypotheses = 0;

startTime = tic;

fprintf('\n========== Generating Office %s Dataset ==========\n', ...
    splitName);

fprintf('Number of scenes: %d\n', numScenes);

for i = 1:numScenes

    %% Frame selection

    sequence = frames(i, 1);
    frameIdx = frames(i, 2);

    sceneCfg = cfg;

    %% Randomize correspondence corruption

    sceneCfg.noiseStd = cfg.noiseRange(1) + ...
        diff(cfg.noiseRange) * rand();

    sceneCfg.outlierRatio = cfg.outlierRange(1) + ...
        diff(cfg.outlierRange) * rand();

    fprintf('\nScene %d / %d | Seq %02d | Frame %06d\n', ...
        i, numScenes, sequence, frameIdx);

    fprintf('Noise: %.2f px | Outliers: %.2f%%\n', ...
        sceneCfg.noiseStd, ...
        100 * sceneCfg.outlierRatio);

    %% Generate scene and hypotheses

    scene = generateOfficeScene( ...
        sceneCfg, sequence, frameIdx);

    [hypotheses, generationStats] = ...
        generateDiverseHypotheses(scene, sceneCfg);

    H = numel(hypotheses);

    totalHypotheses = totalHypotheses + H;

    if H < cfg.numHypotheses
        numIncomplete = numIncomplete + 1;
    end

    if H == 0
        numEmpty = numEmpty + 1;
    end

    %% Allocate arrays

    errors = zeros(cfg.numPoints, H);

    rotations = zeros(3, 3, H);
    translations = zeros(3, H);

    rotationErrors = zeros(1, H);
    translationErrors = zeros(1, H);
    poseLosses = zeros(1, H);

    inlierScores = zeros(1, H);

    %% Evaluate hypotheses

    for h = 1:H

        errors(:, h) = hypotheses(h).errors(:);

        rotations(:, :, h) = hypotheses(h).R;
        translations(:, h) = hypotheses(h).t;

        [rotationErrors(h), ...
         translationErrors(h), ...
         poseLosses(h)] = poseError( ...
            hypotheses(h).R, ...
            hypotheses(h).t, ...
            scene.R, ...
            scene.t);

        inlierScores(h) = sum( ...
            hypotheses(h).errors < cfg.inlierThreshold);

    end

    successfulHypotheses = ...
        rotationErrors < cfg.rotationThreshold & ...
        translationErrors < cfg.translationThreshold;

    %% Store scene

    dataset(i).scene = scene;
    dataset(i).hypotheses = hypotheses;

    dataset(i).reprojectionErrors = errors;

    dataset(i).rotations = rotations;
    dataset(i).translations = translations;

    dataset(i).rotationErrors = rotationErrors;
    dataset(i).translationErrors = translationErrors;
    dataset(i).poseLosses = poseLosses;

    dataset(i).inlierScores = inlierScores;

    dataset(i).successfulHypotheses = ...
        successfulHypotheses;

    dataset(i).numHypotheses = H;

    dataset(i).generationStats = generationStats;

    %% Print statistics

    if H > 0

        fprintf('Minimum pose loss: %.4f\n', ...
            min(poseLosses));

        fprintf('Mean pose loss: %.4f\n', ...
            mean(poseLosses));

        fprintf('Successful hypotheses: %.2f%%\n', ...
            100 * mean(successfulHypotheses));

    else

        warning('No hypotheses generated for scene %d.', i);

    end

end

%% Dataset summary

fprintf('\n========== Office %s Summary ==========\n', ...
    splitName);

fprintf('Total scenes: %d\n', numScenes);

fprintf('Total hypotheses: %d\n', totalHypotheses);

fprintf('Incomplete scenes: %d\n', numIncomplete);

fprintf('Empty scenes: %d\n', numEmpty);

fprintf('Generation time: %.2f seconds\n', ...
    toc(startTime));

end