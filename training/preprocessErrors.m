
function features = preprocessErrors(errors, cfg)

%% Handle Invalid Errors

errors(~isfinite(errors)) = cfg.errorClip;

%% Clip Reprojection Errors

errors = max(errors, 0);
errors = min(errors, cfg.errorClip);

%% Sort Errors for Each Hypothesis

errors = sort(errors, 1, 'ascend');

%% Logarithmic Normalization

features = log1p(errors) / log1p(cfg.errorClip);

%% Convert to Single Precision

features = single(features);

end
