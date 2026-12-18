% potential and kinetic energy (left), dissipated energy (right), in mJ
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws   = {'PMB', 'bilinear'};
names  = {'PMB', 'Bilinear'};
c_pot  = [0.122 0.467 0.706];
c_kin  = [1.000 0.498 0.055];
c_dis  = st.red;
t_end  = [4.45e-5, 7.8e-6];  % time axis end [s], PMB and bilinear
A_BAR  = 1e-6;               % cross-section [m^2]
mJ     = A_BAR * 1e3;        % J/m^2 to mJ

for j = 1:numel(laws)
    e  = sc(strcmp({sc.law}, laws{j}));
    t1 = t_end(j);

    fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_cm], 'Color', 'w');
    theme(fig, 'light');  % R2026a exports dark otherwise
    ax  = axes(fig);  hold(ax, 'on');

    yyaxis(ax, 'left');
    plot(ax, e.t, e.U * mJ, '-',  'Color', c_pot, 'LineWidth', 2, 'DisplayName', '$E_{pot}$');
    plot(ax, e.t, e.K * mJ, '--', 'Color', c_kin, 'LineWidth', 2, 'DisplayName', '$E_{kin}$');
    ylim(ax, [0 1.05 * max(e.U) * mJ]);
    ylabel(ax, 'Energy (mJ)', 'Interpreter', 'latex');

    yyaxis(ax, 'right');
    plot(ax, e.t, e.D * mJ, '-', 'Color', c_dis, 'LineWidth', 2, 'HandleVisibility', 'off');
    ylim(ax, [0 3 * e.Gc * mJ]);
    ylabel(ax, 'Dissipated energy (mJ)', 'Interpreter', 'latex');

    set(ax, st.axes{:}, 'TitleHorizontalAlignment', 'right');
    ax.YAxis(1).Color = 'k';  ax.YAxis(2).Color = c_dis;
    xlim(ax, [0 t1]);
    xlabel(ax, '$t$ (s)', 'Interpreter', 'latex');
    title(ax, names{j}, 'Interpreter', 'latex', 'FontWeight', 'normal');
    legend(ax, 'Interpreter', 'latex', 'Location', 'west', 'Box', 'on');

    name = ['single_crack_twoaxis_' laws{j}];
    exportgraphics(fig, fullfile(here, [name '.png']), 'Resolution', 300);
    exportgraphics(fig, fullfile(here, [name '.eps']), 'Resolution', 600);
    savefig(fig, fullfile(here, [name '.fig']));
    fprintf('%s: t from 0 to %.4g s\n', name, t1);
end
