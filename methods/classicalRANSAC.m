
function [bestHypothesis, scores, bestIdx] = classicalRANSAC(hypotheses, cfg)

    H = numel(hypotheses);
    
    assert(H > 0, 'No valid hypotheses generated.');
    
    scores = zeros(H, 1);
    
    % Score hypotheses by counting inliers
    for h = 1:H
    
        errors = hypotheses(h).errors;
    
        scores(h) = sum(errors < cfg.inlierThreshold);
    
    end
    
    % Select highest-scoring hypothesis
    [~, bestIdx] = max(scores);
    
    bestHypothesis = hypotheses(bestIdx);

end
