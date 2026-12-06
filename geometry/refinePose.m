
function refined = refinePose(hypothesis, scene, cfg)

R = hypothesis.R;
t = hypothesis.t;

options = optimoptions('lsqnonlin', ...
    'Display', 'off', ...
    'MaxIterations', 50, ...
    'FunctionTolerance', 1e-8, ...
    'StepTolerance', 1e-8);

for iter = 1:cfg.refinementIterations

    % Calculate current reprojection errors
    errors = reprojectionErrors( ...
        scene.worldPoints, ...
        scene.imagePoints, ...
        scene.K, R, t);

    % Identify inliers
    inlierIdx = find(errors < cfg.inlierThreshold);

    % Stop if too few inliers remain
    if numel(inlierIdx) < 50
        break;
    end

    % Limit refinement to 100 inliers
    if numel(inlierIdx) > cfg.maxRefinementInliers

        idx = randperm(numel(inlierIdx), ...
            cfg.maxRefinementInliers);

        inlierIdx = inlierIdx(idx);

    end

    worldPoints = scene.worldPoints(inlierIdx, :);
    imagePoints = scene.imagePoints(inlierIdx, :);

    % Convert rotation matrix to rotation vector
    rvec = rotmat2vec3d(R);

    % Six pose parameters
    params0 = [rvec(:); t(:)];

    % Nonlinear least-squares objective
    objective = @(params) poseResiduals( ...
        params, worldPoints, imagePoints, scene.K);

    % Optimize pose
    params = lsqnonlin(objective, params0, ...
        [], [], options);

    % Recover refined rotation and translation
    R = rotvec2mat3d(params(1:3)');
    t = params(4:6);

end

% Store refined hypothesis
refined = hypothesis;

refined.R = R;
refined.t = t;

refined.errors = reprojectionErrors( ...
    scene.worldPoints, ...
    scene.imagePoints, ...
    scene.K, R, t);

end


function residuals = poseResiduals( ...
    params, worldPoints, imagePoints, K)

R = rotvec2mat3d(params(1:3)');
t = params(4:6);

projected = projectPoints(worldPoints, K, R, t);

residuals = projected - imagePoints;
residuals = residuals(:);

end
