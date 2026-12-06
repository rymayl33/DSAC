function frames = sampleOfficeFrames(sequences, numFrames, cfg, seed)
% Sample approximately equal numbers of frames from each sequence.
% Spread samples throughout each recording.

rng(seed);

numSequences = numel(sequences);

frames = zeros(numFrames, 2);

baseCount = floor(numFrames / numSequences);
remainder = mod(numFrames, numSequences);

row = 1;

for i = 1:numSequences

    count = baseCount + (i <= remainder);

    if count == 0
        continue;
    end

    % Divide sequence into temporal intervals
    edges = floor(linspace( ...
        0, cfg.officeFramesPerSequence, count + 1));

    for j = 1:count

        firstFrame = edges(j);
        lastFrame = edges(j+1) - 1;

        frameIdx = randi([firstFrame, lastFrame]);

        frames(row, :) = [sequences(i), frameIdx];

        row = row + 1;

    end

end

% Shuffle frame order
frames = frames(randperm(size(frames, 1)), :);

end