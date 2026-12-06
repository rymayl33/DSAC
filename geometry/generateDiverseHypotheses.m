
function [hypotheses, stats] = generateDiverseHypotheses(scene, cfg)

    %% Initialize

    N = size(scene.worldPoints, 1);

    intrinsics = cameraIntrinsics( ...
        [cfg.fx, cfg.fy], ...
        [cfg.cx, cfg.cy], ...
        [cfg.imageHeight, cfg.imageWidth]);

    hypotheses = struct( ...
        'R', {}, ...
        't', {}, ...
        'errors', {}, ...
        'sampleIndices', {});

    numAccepted = 0;
    numAttempts = 0;

    duplicateRejected = 0;
    pnpRejected = 0;
    invalidRejected = 0;

    maxAttempts = cfg.maxHypothesisAttempts;

    %% Generate Hypotheses

    while numAccepted < cfg.numHypotheses && ...
            numAttempts < maxAttempts

        numAttempts = numAttempts + 1;

        % Randomly sample four correspondences
        sampleIndices = randperm(N, cfg.sampleSize);

        sample3D = scene.worldPoints(sampleIndices, :);
        sample2D = scene.imagePoints(sampleIndices, :);

        %% Reject duplicate 3D points

        if size(unique(sample3D, 'rows'), 1) < cfg.sampleSize

            duplicateRejected = duplicateRejected + 1;
            continue;

        end

        %% Estimate Camera Pose

        [worldPose, ~, status] = estworldpose( ...
            sample2D, ...
            sample3D, ...
            intrinsics, ...
            'MaxNumTrials', 1, ...
            'MaxReprojectionError', ...
            cfg.hypothesisReprojectionThreshold);

        if status ~= 0

            pnpRejected = pnpRejected + 1;
            continue;

        end

        %% Convert to World-to-Camera Transformation

        extrinsics = invert(worldPose);

        R = extrinsics.R;
        t = extrinsics.Translation(:);

        %% Reject Invalid Poses

        if any(~isfinite(R(:))) || any(~isfinite(t))

            invalidRejected = invalidRejected + 1;
            continue;

        end

        %% Calculate Reprojection Errors

        errors = reprojectionErrors( ...
            scene.worldPoints, ...
            scene.imagePoints, ...
            scene.K, R, t);

        if ~any(isfinite(errors))

            invalidRejected = invalidRejected + 1;
            continue;

        end

        %% Store Hypothesis

        numAccepted = numAccepted + 1;

        hypotheses(numAccepted).R = R;
        hypotheses(numAccepted).t = t;
        hypotheses(numAccepted).errors = errors;
        hypotheses(numAccepted).sampleIndices = sampleIndices;

    end

    %% Generation Statistics

    stats.numAccepted = numAccepted;
    stats.numAttempts = numAttempts;

    stats.duplicateRejected = duplicateRejected;
    stats.pnpRejected = pnpRejected;
    stats.invalidRejected = invalidRejected;

    stats.acceptanceRate = ...
        numAccepted / max(numAttempts, 1);

    %% Display Results

    fprintf('\n--- Diverse Hypothesis Generation ---\n');

    fprintf('Generated %d hypotheses in %d attempts.\n', ...
        numAccepted, numAttempts);

    fprintf('Acceptance rate: %.2f%%\n', ...
        100 * stats.acceptanceRate);

    fprintf('Duplicate samples rejected: %d\n', ...
        duplicateRejected);

    fprintf('PnP failures: %d\n', pnpRejected);

    fprintf('Invalid poses rejected: %d\n', ...
        invalidRejected);

    if numAccepted < cfg.numHypotheses

        warning('Could not generate all requested hypotheses.');

    end

end
