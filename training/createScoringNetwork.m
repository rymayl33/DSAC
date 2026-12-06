
function net = createScoringNetwork(cfg)

%% Define Network Architecture

layers = [

featureInputLayer( ...
cfg.numPoints, ...
'Normalization', 'none', ...
'Name', 'input')

fullyConnectedLayer( ...
cfg.hiddenSize1, ...
'Name', 'fc1')

reluLayer('Name', 'relu1')

fullyConnectedLayer( ...
cfg.hiddenSize2, ...
'Name', 'fc2')

reluLayer('Name', 'relu2')

fullyConnectedLayer(1, ...
'Name', 'score')

];

%% Create Differentiable Network

net = dlnetwork(layers);

end
