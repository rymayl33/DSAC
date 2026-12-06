function frame = loadOfficeFrame(cfg, sequence, frameIdx)
% Load a frame from the 7-Scenes Office dataset.

%% Construct paths

seqDir = fullfile(cfg.officeDataDir, ...
    sprintf('seq-%02d', sequence));

frameName = sprintf('frame-%06d', frameIdx);

rgbPath = fullfile(seqDir, ...
    [frameName '.color.png']);

depthPath = fullfile(seqDir, ...
    [frameName '.depth.png']);

posePath = fullfile(seqDir, ...
    [frameName '.pose.txt']);

%% Load frame

rgb = imread(rgbPath);
rawDepth = imread(depthPath);
pose = readmatrix(posePath);

assert(isequal(size(pose), [4, 4]), ...
    'Invalid camera pose dimensions.');

assert(all(isfinite(pose(:))), ...
    'Nonfinite camera pose.');

%% Process depth

depth = double(rawDepth) / cfg.officeDepthScale;

validMask = rawDepth > 0 & ...
    rawDepth < 65535 & ...
    depth >= cfg.officeMinDepth & ...
    depth <= cfg.officeMaxDepth;

depth(~validMask) = NaN;

%% Extract camera-to-world transformation

Rcw = pose(1:3, 1:3);
tcw = pose(1:3, 4);

% Check rotation before correction
assert(norm(Rcw' * Rcw - eye(3), 'fro') < 1e-2, ...
    'Invalid rotation matrix.');

% Project onto SO(3)
[U, ~, V] = svd(Rcw);

D = diag([1, 1, det(U * V')]);

Rcw = U * D * V';

%% Convert to world-to-camera convention

R = Rcw';
t = -R * tcw;

%% Store frame

frame.rgb = rgb;
frame.depth = depth;
frame.validMask = validMask;

frame.Rcw = Rcw;
frame.tcw = tcw;

frame.R = R;
frame.t = t;

frame.K = cfg.officeK;

frame.cameraCenter = tcw;

frame.sequence = sequence;
frame.frameIdx = frameIdx;

end