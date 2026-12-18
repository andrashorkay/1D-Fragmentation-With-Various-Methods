% potential and kinetic energy in J, 1 mm x 1 mm bar
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws   = {'PMB', 'bilinear'};
names  = {'PMB', 'Bilinear'};
c_pot  = [0.122 0.467 0.706];
c_kin  = [1.000 0.498 0.055];
t_end  = [4.45e-5, 7.8e-6];  % time axis end [s], PMB and bilinear
A_BAR  = 1e-6;               % cross-section [m^2]

for j = 1:numel(laws)
    e = sc(strcmp({sc.law}, laws{j}));

    fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_cm], 'Color', 'w');
    theme(fig, 'light');  % R2026a exports dark otherwise
    ax  = axes(fig);  hold(ax, 'on');
    plot(ax, e.t, e.U * A_BAR, '-',  'Color', c_pot, 'LineWidth', 2, 'DisplayName', '$E_{pot}$');
    plot(ax, e.t, e.K * A_BAR, '--', 'Color', c_kin, 'LineWidth', 2, 'DisplayName', '$E_{kin}$');
    set(ax, st.axes{:});
    xlim(ax, [0 t_end(j)]);
    ylim(ax, [0 1.05 * max(e.U) * A_BAR]);
    xlabel(ax, '$t$ (s)', 'Interpreter', 'latex');
    ylabel(ax, 'Energy (J)', 'Interpreter', 'latex');
    title(ax, names{j}, 'Interpreter', 'latex', 'FontWeight', 'normal');
    legend(ax, 'Interpreter', 'latex', 'Location', 'west', 'Box', 'on');

    name = ['energy_joules_' laws{j}];
    exportgraphics(fig, fullfile(here, [name '.png']), 'Resolution', 300);
    exportgraphics(fig, fullfile(here, [name '.eps']), 'Resolution', 600);
    savefig(fig, fullfile(here, [name '.fig']));
    fprintf('%s: peak E_pot %.4g J, E_pot + E_kin at %.3g s: %.4g J\n', name, max(e.U) * A_BAR, ...
            t_end(j), interp1(e.t, (e.U + e.K) * A_BAR, t_end(j)));
end
