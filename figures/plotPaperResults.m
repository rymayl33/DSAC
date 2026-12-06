clear;
clc;
close all;

%% Setup

projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(projectRoot));

style = paperPlotStyle();

resultsDir = fullfile(projectRoot, ...
    'results', 'office');

outputDir = fullfile(projectRoot, ...
    'paper', 'figures');

%% Load results

test = load(fullfile(resultsDir, ...
    'test', 'office_test_results.mat'));

robustness = load(fullfile(resultsDir, ...
    'outlier_robustness.mat'));

hypothesisCount = load(fullfile(resultsDir, ...
    'hypothesis_count.mat'));

%% Figure 3: Entropy reproduction

T = test.entropyTable;

values = [
    T.OriginalPaper, ...
    T.LogTargets, ...
    T.LinearTargets
    ];

fig = figure( ...
    'Units', 'inches', ...
    'Position', [1, 1, style.singleWidth, 2.6]);

b = bar(values, 'grouped');

b(1).FaceColor = [0.40, 0.40, 0.40];
b(2).FaceColor = [0.00, 0.45, 0.74];
b(3).FaceColor = [0.85, 0.33, 0.10];

for k = 1:numel(b)
    b(k).EdgeColor = 'none';
end

set(gca, ...
    'XTick', 1:3, ...
    'XTickLabel', {'Componentwise', 'SoftAM', 'DSAC'});

ylabel('Mean entropy (nats)');

ylim([0, 6]);
yticks(0:1:6);

grid on;

legend({
    'Brachmann et al.'
    'Ours (log)'
    'Ours (linear)'
    }, ...
    'Location', 'northoutside', ...
    'NumColumns', 3, ...
    'FontSize', 7);

exportPaperFigure(fig, outputDir, ...
    'fig03_entropy_reproduction');

%% Figure 5: Outlier robustness

x = 100 * robustness.outlierRatios(:);

% RANSAC, Log DSAC, Log SoftAM,
% Linear DSAC, Linear SoftAM.
indices = [1, 3, 4, 6, 7];

labels = {
    'RANSAC'
    'Log DSAC'
    'Log SoftAM'
    'Linear DSAC'
    'Linear SoftAM'
};

colors = [
    style.ransac
    style.logDSACRefined
    style.logSoftAM
    style.linearDSAC
    style.linearSoftAM
];

markers = {'o', 's', '^', 'd', 'v'};
lineStyles = {'-', '-', '-', '--', '--'};

plotData = {
    robustness.meanRawSuccess
    robustness.meanRefinedSuccess
    robustness.meanRawLoss
    robustness.meanRefinedLoss
};

panelTitles = {
    '(a) Before refinement'
    '(b) After refinement'
    '(c) Before refinement'
    '(d) After refinement'
};

fig = figure( ...
    'Units', 'inches', ...
    'Position', [1, 1, style.doubleWidth, 4.6]);

layout = tiledlayout(2, 2, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

for p = 1:4

    ax = nexttile;
    hold(ax, 'on');

    Y = plotData{p};

    for m = 1:numel(indices)

        plot(ax, x, Y(:, indices(m)), ...
            'Color', colors(m, :), ...
            'Marker', markers{m}, ...
            'LineStyle', lineStyles{m}, ...
            'DisplayName', labels{m});

    end

    if p <= 2

        if p == 1
            oracle = robustness.meanOracleRawSuccess;
        else
            oracle = robustness.meanOracleRefinedSuccess;
        end

        plot(ax, x, oracle, 'k:', ...
            'LineWidth', 1.5, ...
            'DisplayName', 'Oracle');

        ylabel('Localization success (%)');
        ylim([0, 105]);
        yticks(0:20:100);

    else

        set(ax, 'YScale', 'log');
        ylabel('Mean pose loss');

    end

    xlabel('Outlier ratio (%)');
    title(panelTitles{p});

    xlim([0, 90]);
    xticks(0:10:90);

    grid on;

    if p == 1
        lgd = legend(ax, 'show');
        lgd.NumColumns = 3;
        lgd.Layout.Tile = 'north';
    end

end

exportPaperFigure(fig, outputDir, ...
    'fig05_outlier_robustness');

%% Figure 6: Hypothesis count

x = hypothesisCount.hypothesisCounts(:);

indices = [1, 4, 5];

labels = {
    'RANSAC'
    'DSAC'
    'SoftAM'
    };

colors = [
    style.ransac
    style.logDSACRefined
    style.logSoftAM
    ];

markers = {'o', 's', '^'};
lineStyles = {'-', '-', '-'};

fig = figure( ...
    'Units', 'inches', ...
    'Position', [1, 1, style.doubleWidth, 2.9]);

layout = tiledlayout(1, 2, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

for p = 1:2

    ax = nexttile;
    hold(ax, 'on');

    if p == 1

        Y = hypothesisCount.meanRawSuccess;
        oracle = hypothesisCount.meanOracleRawSuccess;
        panelTitle = '(a) Before refinement';

    else

        Y = hypothesisCount.meanRefinedSuccess;
        oracle = hypothesisCount.meanOracleRefinedSuccess;
        panelTitle = '(b) After refinement';

    end

    for m = 1:numel(indices)

        semilogx(ax, x, Y(:, indices(m)), ...
            'Color', colors(m, :), ...
            'Marker', markers{m}, ...
            'LineStyle', lineStyles{m}, ...
            'DisplayName', labels{m});

    end

    semilogx(ax, x, oracle, 'k:', ...
        'LineWidth', 1.5, ...
        'DisplayName', 'Oracle');

    set(ax, 'XScale', 'log');

    xticks(x);
    xticklabels(string(x));
    xlim([min(x), max(x)]);

    xlabel('Number of accepted hypotheses');
    ylabel('Localization success (%)');

    title(panelTitle);

    if p == 1
        ylim([0, 105]);
    else
        ylim([75, 102]);
    end

    grid on;

    if p == 1
        lgd = legend(ax, 'show');
        lgd.NumColumns = 4;
        lgd.Layout.Tile = 'north';
    end

end

exportPaperFigure(fig, outputDir, ...
    'fig06_hypothesis_count');