
function loss = softamPoseLoss(poseVector, Rgt, tgt)

%% Convert Pose Vector

[R, t] = vectorToPose(poseVector);

%% Calculate Pose Loss

[~, ~, loss] = poseError(R, t, Rgt, tgt);

end
