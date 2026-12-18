% energies of both laws: whole run (top) and around the crack (bottom)
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws  = {'PMB', 'bilinear'};
names = {'PMB', 'Bilinear'};
us    = 1e6;

fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_tiled_cm(1) 22], 'Color', 'w');
theme(fig, 'light');  % R2026a exports dark otherwise
tl  = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for j = 1:numel(laws)
    e   = sc(strcmp({sc.law}, laws{j}));
    t   = e.t * us;
    t99 = t(find(e.D > 0.99 * e.D(end), 1));  % time D reaches 99 % of its final value
    G   = e.Gc;

    ax = nexttile(tl, j);  hold(ax, 'on');
    hU = plot(ax, t, e.U / G, '--', 'Color', st.red,  'LineWidth', 2, 'DisplayName', 'Strain energy, $U$');
    hK = plot(ax, t, e.K / G, '-',  'Color', 'k',     'LineWidth', 1.5, 'DisplayName', 'Kinetic energy, $K$');
    hD = plot(ax, t, e.D / G, ':',  'Color', st.blue, 'LineWidth', 2.5, 'DisplayName', 'Dissipated energy, $D$');
    set(ax, st.axes{:}, 'TitleHorizontalAlignment', 'right');
    xlim(ax, [0 t99 + 2]);  yl = ylim(ax);  ylim(ax, [0 1.05 * max(e.U) / G]);
    title(ax, sprintf('(%s) %s', char('a' + j - 1), names{j}), 'Interpreter', 'latex', 'FontWeight', 'normal');
    xlabel(ax, '$t$ ($\mu$s)', 'Interpreter', 'latex');
    if j == 1, ylabel(ax, 'Energy / $G_c$', 'Interpreter', 'latex'); end

    ax = nexttile(tl, j + 2);  hold(ax, 'on');
    win = [t99 - 0.6, t99 + 1.4];  % zoom window [us]
    yyaxis(ax, 'left');
    plot(ax, t, e.U / G, '--', 'Color', st.red, 'LineWidth', 2);
    plot(ax, t, e.K / G, '-',  'Color', 'k',    'LineWidth', 1.5);
    ylim(ax, [0 1.05 * max(e.U) / G]);
    if j == 1, ylabel(ax, '$U$, $K$ / $G_c$', 'Interpreter', 'latex'); end
    yyaxis(ax, 'right');
    yline(ax, 1, '-', 'Color', st.blue, 'LineWidth', 0.8);
    plot(ax, t, e.D / G, ':', 'Color', st.blue, 'LineWidth', 2.5);
    ylim(ax, [0 1.2]);
    if j == 2, ylabel(ax, '$D$ / $G_c$', 'Interpreter', 'latex'); end
    set(ax, st.axes{:}, 'TitleHorizontalAlignment', 'right');
    ax.YAxis(1).Color = 'k';  ax.YAxis(2).Color = st.blue;
    xlim(ax, win);
    xlabel(ax, '$t$ ($\mu$s)', 'Interpreter', 'latex');
    title(ax, sprintf('(%s) %s, around the crack', char('c' + j - 1), names{j}), ...
          'Interpreter', 'latex', 'FontWeight', 'normal');
end
lg = legend([hU hK hD], 'Interpreter', 'latex', 'Orientation', 'horizontal', 'Box', 'off');
lg.Layout.Tile = 'south';
title(tl, sprintf('Bar fixed on the left, pulled at %g m/s on the right, breaking only at its centre', ...
      sc(1).v_end), 'Interpreter', 'latex', 'FontSize', st.font_size);

exportgraphics(fig, fullfile(here, 'single_crack.png'), 'Resolution', 300);
exportgraphics(fig, fullfile(here, 'single_crack.eps'), 'Resolution', 600);
savefig(fig, fullfile(here, 'single_crack.fig'));
