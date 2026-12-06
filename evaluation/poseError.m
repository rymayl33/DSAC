
function [rotationError, translationError, poseLoss] = poseError(R, t, Rgt, tgt)

    % Relative rotation
    Rrel = R * Rgt';
    
    % Rotation error in degrees
    cosTheta = (trace(Rrel) - 1) / 2;
    
    % Prevent numerical issues with acos
    cosTheta = max(-1, min(1, cosTheta));
    
    rotationError = acosd(cosTheta);
    
    % Camera centers in world coordinates
    C = -R' * t;
    Cgt = -Rgt' * tgt;
    
    % Translation error in meters
    translationError = norm(C - Cgt);
    
    % DSAC pose loss: degrees and centimeters
    poseLoss = max(rotationError, 100 * translationError);

end
