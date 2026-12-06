function exportPaperFigure(fig, outputDir, filename)
%EXPORTPAPERFIGURE Export vector PDF and high-resolution PNG.

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

% Force light-theme formatting.
fig.Color = 'white';

axesHandles = findall(fig, 'Type', 'axes');

for k = 1:numel(axesHandles)
    ax = axesHandles(k);

    ax.Color = 'white';
    ax.XColor = 'black';
    ax.YColor = 'black';
    ax.ZColor = 'black';

    ax.Title.Color = 'black';
    ax.XLabel.Color = 'black';
    ax.YLabel.Color = 'black';
    ax.ZLabel.Color = 'black';

    ax.GridColor = [0.3, 0.3, 0.3];
    ax.MinorGridColor = [0.5, 0.5, 0.5];
end

legendHandles = findall(fig, 'Type', 'legend');

for k = 1:numel(legendHandles)
    legendHandles(k).Color = 'white';
    legendHandles(k).TextColor = 'black';
end

drawnow;

exportgraphics(fig, ...
    fullfile(outputDir, [filename, '.pdf']), ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'white');

exportgraphics(fig, ...
    fullfile(outputDir, [filename, '.png']), ...
    'Resolution', 600, ...
    'BackgroundColor', 'white');

savefig(fig, ...
    fullfile(outputDir, [filename, '.fig']));

fprintf('Exported: %s\n', filename);

end