
function cfg = config()

    % Reproducibility
    cfg.seed = 42;
    
    % Camera parameters
    cfg.imageWidth = 640;
    cfg.imageHeight = 480;
    
    cfg.fx = 500;
    cfg.fy = 500;
    cfg.cx = cfg.imageWidth / 2;
    cfg.cy = cfg.imageHeight / 2;
    
    cfg.K = [cfg.fx, 0, cfg.cx;
        0, cfg.fy, cfg.cy;
        0, 0, 1];
    
    % Synthetic data parameters
    cfg.numPoints = 200;
    cfg.minDepth = 2;
    cfg.maxDepth = 8;
    
    cfg.noiseStd = 1.0;
    cfg.outlierRatio = 0.3;
    
    % RANSAC parameters (from DSAC paper)
    cfg.numHypotheses = 256;
    cfg.sampleSize = 4;
    cfg.inlierThreshold = 10;
    cfg.refinementIterations = 8;
    cfg.maxRefinementInliers = 100;
    
    % Evaluation thresholds
    cfg.rotationThreshold = 5;       % degrees
    cfg.translationThreshold = 0.05; % meters

    %% Synthetic Dataset Settings

    cfg.randomizePose = false;

    cfg.rotationRange = 30;       % Degrees
    cfg.translationRange = 0.5;   % Meters

    cfg.noiseRange = [0.5, 3.0];
    cfg.outlierRange = [0.1, 0.6];

    %% Dataset Sizes

    cfg.numTrainScenes = 100;
    cfg.numValScenes = 20;
    cfg.numTestScenes = 50;

    %% Diverse Hypothesis Generation

    cfg.maxHypothesisAttempts = 10000;
    cfg.hypothesisReprojectionThreshold = 100;

    %% Scoring Network Parameters

    cfg.errorClip = 1000;       % Maximum reprojection error
    cfg.hiddenSize1 = 128;
    cfg.hiddenSize2 = 64;

    %% Componentwise Pretraining

    cfg.pretrainEpochs = 50;
    cfg.pretrainBatchSize = 256;
    cfg.pretrainLearningRate = 1e-3;

    cfg.scoreBeta = 1.0;
    cfg.scoreTargetMode = 'log';

    %% DSAC Fine-Tuning Parameters

    cfg.dsacEpochs = 50;
    cfg.dsacLearningRate = 1e-4;
    cfg.dsacTemperature = 1.0;

    %% SoftAM Fine-Tuning Parameters

    cfg.softamEpochs = 50;
    cfg.softamLearningRate = 1e-4;
    cfg.softamTemperature = 1.0;
    cfg.softamRotationStep = 1e-5;
    cfg.softamTranslationStep = 1e-5;

    %% Office Dataset Settings

    cfg.officeDataDir = fullfile( ...
        fileparts(mfilename('fullpath')), ...
        'data', 'office');

    cfg.officeNumTrainFrames = 100;
    cfg.officeNumValFrames = 20;
    cfg.officeNumTestFrames = 50;

    cfg.officeDepthScale = 1000; % Expected mm to meters

    % Official dataset splits
    cfg.officeOfficialTrainSeqs = [1, 3, 4, 5, 8, 10];
    cfg.officeOfficialTestSeqs = [2, 6, 7, 9];

    % Experimental splits
    cfg.officeTrainSeqs = [1, 3, 4, 5, 8];
    cfg.officeValSeqs = [10];
    cfg.officeTestSeqs = [2, 6, 7, 9];

    % Available frames per sequence
    cfg.officeFramesPerSequence = 1000;

    % Number of frames to sample
    cfg.officeNumTrainFrames = 100;
    cfg.officeNumValFrames = 20;
    cfg.officeNumTestFrames = 50;

    % Office depth camera intrinsics
    cfg.officeFx = 585;
    cfg.officeFy = 585;
    cfg.officeCx = 320;
    cfg.officeCy = 240;

    cfg.officeImageWidth = 640;
    cfg.officeImageHeight = 480;

    cfg.officeK = [
        cfg.officeFx, 0, cfg.officeCx;
        0, cfg.officeFy, cfg.officeCy;
        0, 0, 1
        ];

    cfg.officeMinDepth = 0.5;
    cfg.officeMaxDepth = 8.0;
    cfg.officeMargin = 40;

end
