function sample = subsetHypotheses(fullSample, indices)
%SUBSETHYPOTHESES Extract a consistent subset of hypotheses.

H = fullSample.numHypotheses;

indices = indices(:)';

assert(~isempty(indices), ...
    'Hypothesis subset cannot be empty.');

assert(all(indices >= 1 & indices <= H), ...
    'Hypothesis indices are out of range.');

assert(numel(unique(indices)) == numel(indices), ...
    'Hypothesis indices must be unique.');

sample = fullSample;

%% Original hypotheses

sample.hypotheses = ...
    fullSample.hypotheses(indices);

sample.reprojectionErrors = ...
    fullSample.reprojectionErrors(:, indices);

sample.rotations = ...
    fullSample.rotations(:, :, indices);

sample.translations = ...
    fullSample.translations(:, indices);

%% Per-hypothesis fields

fields = {
    'rotationErrors'
    'translationErrors'
    'poseLosses'
    'inlierScores'
    'successfulHypotheses'
    'refinedHypotheses'
    'refinedRotationErrors'
    'refinedTranslationErrors'
    'refinedPoseLosses'
    'refinedSuccessfulHypotheses'
    'refinementApplied'
    'refinementFailed'
    };

for f = 1:numel(fields)

    fieldName = fields{f};

    if isfield(fullSample, fieldName)

        values = fullSample.(fieldName);

        assert(numel(values) == H, ...
            'Unexpected size for field: %s', ...
            fieldName);

        sample.(fieldName) = values(indices);

    end

end

sample.numHypotheses = numel(indices);

end