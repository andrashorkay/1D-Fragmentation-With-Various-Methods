% (E_pot + E_kin)/W on top, (W - E_pot - E_kin)/(Gc*A) below
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws   = {'PMB', 'bilinear'};
names  = {'PMB', 'Bilinear'};
t_end  = [4.45e-5, 7.8e-6];  % time axis end [s], PMB and bilinear
y_top  = [0.85 1.02];
y_bot  = [0 1.2];

for j = 1:numel(laws)
    e  = sc(strcmp({sc.law}, laws{j}));
    [~, kc] = max(e.U);                      % crack = peak strain energy
    W  = e.W;  W(W < 1e-3 * e.W(kc)) = NaN;  % skip t ~ 0 where W ~ 0
    top  = (e.U + e.K) ./ W;
    miss = (e.W - e.U - e.K) / e.Gc;  % energy lost, in Gc*A
    k1 = find(e.t <= t_end(j), 1, 'last');

    fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_cm(1) 1.5 * st.fig_size_cm(2)], ...
                 'Color', 'w');
                 theme(fig, 'light');  % R2026a exports dark otherwise
    tl  = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

    ax1 = nexttile(tl);  hold(ax1, 'on');
    yline(ax1, 1, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1);
    plot(ax1, e.t, top, '-', 'Color', 'k', 'LineWidth', 2);
    text(ax1, 0.97 * e.t(kc), top(k1), sprintf('%.3f $\\rightarrow$', top(k1)), 'Interpreter', 'latex', ...
         'FontSize', st.font_size, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'top');
    set(ax1, st.axes{:}, 'XTickLabel', []);
    ylim(ax1, y_top);
    ylabel(ax1, '$(E_{pot} + E_{kin}) / W$', 'Interpreter', 'latex');
    title(ax1, names{j}, 'Interpreter', 'latex', 'FontWeight', 'normal');

    ax2 = nexttile(tl);  hold(ax2, 'on');
    yline(ax2, 1, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1);
    plot(ax2, e.t, miss, '-', 'Color', st.red, 'LineWidth', 2);
    text(ax2, 0.97 * e.t(kc), miss(k1), sprintf('%.3f $\\rightarrow$', miss(k1)), 'Color', st.red, ...
         'Interpreter', 'latex', 'FontSize', st.font_size, 'HorizontalAlignment', 'right', ...
         'VerticalAlignment', 'bottom');
    set(ax2, st.axes{:});
    ylim(ax2, y_bot);
    xlabel(ax2, '$t$ (s)', 'Interpreter', 'latex');
    ylabel(ax2, '$(W - E_{pot} - E_{kin}) / G_c A$', 'Interpreter', 'latex');

    linkaxes([ax1 ax2], 'x');
    xlim(ax2, [0 t_end(j)]);

    name = ['energy_balance_' laws{j}];
    exportgraphics(fig, fullfile(here, [name '.png']), 'Resolution', 300);
    exportgraphics(fig, fullfile(here, [name '.eps']), 'Resolution', 600);
    savefig(fig, fullfile(here, [name '.fig']));
    fprintf('%s: at %.3g s (E_pot + E_kin)/W = %.4f, (W - E_pot - E_kin)/(Gc A) = %.4f\n', ...
            name, e.t(k1), top(k1), miss(k1));
end
