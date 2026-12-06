
function [loss, poseGradient] = softamPoseGradient( ...
    poseVector, Rgt, tgt, cfg)

%% Prepare Pose

poseVector = double(poseVector(:));

assert(numel(poseVector) == 6, ...
    'Expected six pose parameters.');

%% Evaluate Original Pose Loss

loss = softamPoseLoss(poseVector, Rgt, tgt);

%% Finite Difference Step Sizes

stepSizes = [
    repmat(cfg.softamRotationStep, 3, 1);
    repmat(cfg.softamTranslationStep, 3, 1)
    ];

%% Initialize Gradient

poseGradient = zeros(6, 1);

%% Central Finite Differences

for k = 1:6

    step = stepSizes(k);

    posePlus = poseVector;
    poseMinus = poseVector;

    posePlus(k) = posePlus(k) + step;
    poseMinus(k) = poseMinus(k) - step;

    lossPlus = softamPoseLoss( ...
        posePlus, Rgt, tgt);

    lossMinus = softamPoseLoss( ...
        poseMinus, Rgt, tgt);

    poseGradient(k) = ...
        (lossPlus - lossMinus) / (2 * step);

end

%% Verify Numerical Stability

assert(isfinite(loss), ...
    'Nonfinite SoftAM pose loss.');

assert(all(isfinite(poseGradient)), ...
    'Nonfinite SoftAM pose gradient.');

end
