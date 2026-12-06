function dataset = useRefinedTargets(dataset)
% Use refined pose losses as DSAC training/evaluation targets.
% Preserve original hypothesis inputs and scoring information.
%
% This modifies only the in-memory dataset copy.

for i = 1:numel(dataset)

    sample = dataset(i);

    assert(isfield(sample, 'refinedPoseLosses'), ...
        'Refined pose losses are missing.');

    assert(numel(sample.refinedPoseLosses) == ...
        sample.numHypotheses, ...
        'Hypothesis count mismatch.');

    assert(all(isfinite(sample.refinedPoseLosses)), ...
        'Nonfinite refined pose losses.');

    % Preserve original targets
    dataset(i).originalPoseLosses = ...
        sample.poseLosses;

    dataset(i).originalRotationErrors = ...
        sample.rotationErrors;

    dataset(i).originalTranslationErrors = ...
        sample.translationErrors;

    dataset(i).originalSuccessfulHypotheses = ...
        sample.successfulHypotheses;

    % Use refined targets
    dataset(i).poseLosses = ...
        sample.refinedPoseLosses;

    dataset(i).rotationErrors = ...
        sample.refinedRotationErrors;

    dataset(i).translationErrors = ...
        sample.refinedTranslationErrors;

    dataset(i).successfulHypotheses = ...
        sample.refinedSuccessfulHypotheses;

end

end