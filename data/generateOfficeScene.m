function scene = generateOfficeScene(cfg, sequence, frameIdx)
% Generate 2D-3D correspondences using real Office depth data
% with controlled synthetic correspondence corruption.

%% Load Office frame

frame = loadOfficeFrame(cfg, sequence, frameIdx);

N = cfg.numPoints;
K = frame.K;

%% Select valid depth pixels

validMask = frame.validMask;

margin = cfg.officeMargin;

validMask(1:margin, :) = false;
validMask(end-margin+1:end, :) = false;

validMask(:, 1:margin) = false;
validMask(:, end-margin+1:end) = false;

validIndices = find(validMask);

assert(numel(validIndices) >= N, ...
    'Insufficient valid depth pixels.');

sampleIndices = validIndices( ...
    randperm(numel(validIndices), N));

[v, u] = ind2sub(size(frame.depth), sampleIndices);

u = double(u);
v = double(v);

z = frame.depth(sampleIndices);

% Convert MATLAB array indices to zero-based image coordinates
u = u - 1;
v = v - 1;

%% Backproject depth pixels into camera coordinates

x = (u - cfg.officeCx) .* z / cfg.officeFx;
y = (v - cfg.officeCy) .* z / cfg.officeFy;

cameraPoints = [x, y, z];

%% Transform into world coordinates

cleanWorldPoints = ...
    (frame.Rcw * cameraPoints' + frame.tcw)';

cleanImagePoints = [u, v];

worldPoints = cleanWorldPoints;

%% Add Gaussian image noise

imagePoints = cleanImagePoints + ...
    cfg.noiseStd * randn(N, 2);

%% Introduce incorrect correspondences

numOutliers = round(cfg.outlierRatio * N);

inlierMask = true(N, 1);

outlierIndices = randperm(N, numOutliers);

for i = 1:numOutliers

    idx = outlierIndices(i);

    wrongIdx = randi(N);

    while wrongIdx == idx
        wrongIdx = randi(N);
    end

    worldPoints(idx, :) = ...
        cleanWorldPoints(wrongIdx, :);

    inlierMask(idx) = false;

end

%% Store scene in existing format

scene.worldPoints = worldPoints;
scene.cleanWorldPoints = cleanWorldPoints;

scene.imagePoints = imagePoints;
scene.cleanImagePoints = cleanImagePoints;

scene.R = frame.R;
scene.t = frame.t;
scene.K = K;

scene.inlierMask = inlierMask;
scene.cameraCenter = frame.cameraCenter;

scene.noiseStd = cfg.noiseStd;
scene.outlierRatio = cfg.outlierRatio;

scene.sequence = sequence;
scene.frameIdx = frameIdx;

end