
function [R, t] = vectorToPose(poseVector)

%% Verify Input

assert(numel(poseVector) == 6, ...
    'Pose vector must contain six elements.');

poseVector = poseVector(:);

%% Extract Rotation and Translation

rotationVector = poseVector(1:3);

t = poseVector(4:6);

%% Convert Rotation Vector to Matrix

R = rotvec2mat3d(rotationVector');

end
