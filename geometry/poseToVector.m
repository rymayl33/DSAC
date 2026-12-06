
function poseVector = poseToVector(R, t)

%% Convert Rotation Matrix to Axis-Angle

rotationVector = rotmat2vec3d(R);

%% Combine Rotation and Translation

poseVector = [
    rotationVector(:);
    t(:)
    ];

end
