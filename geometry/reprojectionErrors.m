
function errors = reprojectionErrors(worldPoints, imagePoints, K, R, t)

    % Project 3D points using the estimated pose
    projectedPoints = projectPoints(worldPoints, K, R, t);
    
    % Euclidean distance between observed and projected pixels
    errors = vecnorm(projectedPoints - imagePoints, 2, 2);
    
    % Reject points behind the camera
    cameraPoints = R * worldPoints' + t;
    errors(cameraPoints(3, :)' <= 0) = inf;
    
    % Handle invalid projections
    errors(~isfinite(errors)) = inf;

end
