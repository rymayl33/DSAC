function cfg = officeConfig()
% Load configuration with Office-specific camera parameters.

cfg = config();

%% Override camera intrinsics for Office

cfg.fx = cfg.officeFx;
cfg.fy = cfg.officeFy;

cfg.cx = cfg.officeCx;
cfg.cy = cfg.officeCy;

cfg.imageWidth = cfg.officeImageWidth;
cfg.imageHeight = cfg.officeImageHeight;

cfg.K = cfg.officeK;

%% Override depth range

cfg.minDepth = cfg.officeMinDepth;
cfg.maxDepth = cfg.officeMaxDepth;

end