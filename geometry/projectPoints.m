
function imagePoints = projectPoints(worldPoints, K, R, t)

    % worldPoints: N x 3
    % K: 3 x 3 intrinsic matrix
    % R: 3 x 3 world-to-camera rotation
    % t: 3 x 1 world-to-camera translation
    
    % Transform world coordinates into camera coordinates
    cameraPoints = R * worldPoints' + t;
    
    % Apply camera intrinsics
    projected = K * cameraPoints;
    
    % Convert homogeneous coordinates to pixel coordinates
    imagePoints = projected(1:2, :) ./ projected(3, :);
    
    % Return N x 2 image coordinates
    imagePoints = imagePoints';

end
