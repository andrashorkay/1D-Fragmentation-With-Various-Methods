% E_pot/W, E_kin/W and their sum; right axis: energy lost, in units of Gc*A
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws   = {'PMB', 'bilinear'};
names  = {'PMB', 'Bilinear'};
c_pot  = [0.122 0.467 0.706];
c_kin  = [1.000 0.498 0.055];
c_mis  = st.red;
t_end  = [4.45e-5, 7.8e-6];  % time axis end [s], PMB and bilinear

for j = 1:numel(laws)
    e  = sc(strcmp({sc.law}, laws{j}));
    [~, kc] = max(e.U);                      % crack = peak strain energy
    W  = e.W;  W(W < 1e-3 * e.W(kc)) = NaN;  % skip t ~ 0 where W ~ 0
    miss = (e.W - e.U - e.K) / e.Gc;         % energy lost, in Gc*A
    k1 = find(e.t <= t_end(j), 1, 'last');

    fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_cm], 'Color', 'w');
    theme(fig, 'light');  % R2026a exports dark otherwise
    ax  = axes(fig);  hold(ax, 'on');

    yyaxis(ax, 'left');
    plot(ax, e.t, e.U ./ W, '-',  'Color', c_pot, 'LineWidth', 2, 'DisplayName', '$E_{pot}/W$');
    plot(ax, e.t, e.K ./ W, '--', 'Color', c_kin, 'LineWidth', 2, 'DisplayName', '$E_{kin}/W$');
    plot(ax, e.t, (e.U + e.K) ./ W, '-', 'Color', 'k', 'LineWidth', 1.2, ...
         'DisplayName', '$(E_{pot} + E_{kin})/W$');
    ylim(ax, [0 1.1]);
    ylabel(ax, 'Energy / $W$', 'Interpreter', 'latex');

    yyaxis(ax, 'right');
    plot(ax, e.t, miss, '-', 'Color', c_mis, 'LineWidth', 2, ...
         'DisplayName', '$(W - E_{pot} - E_{kin})/G_c A$');
    text(ax, 0.97 * e.t(kc), miss(k1), sprintf('$%.3f\\,G_c A$ $\\rightarrow$', miss(k1)), ...
         'Color', c_mis, 'Interpreter', 'latex', 'FontSize', st.font_size, ...
         'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
    ylim(ax, [0 1.5]);
    ylabel(ax, '$(W - E_{pot} - E_{kin}) / G_c A$', 'Interpreter', 'latex');

    set(ax, st.axes{:});
    ax.YAxis(1).Color = 'k';  ax.YAxis(2).Color = c_mis;
    xlim(ax, [0 t_end(j)]);
    xlabel(ax, '$t$ (s)', 'Interpreter', 'latex');
    title(ax, names{j}, 'Interpreter', 'latex', 'FontWeight', 'normal');
    lg = legend(ax, 'Interpreter', 'latex', 'Box', 'on');
    lg.Units = ax.Units;  % legend in the empty middle
    lg.Position(1:2) = ax.Position(1:2) + [0.45 0.47] .* ax.Position(3:4) - lg.Position(3:4) / 2;

    name = ['energy_split_' laws{j}];
    exportgraphics(fig, fullfile(here, [name '.png']), 'Resolution', 300);
    exportgraphics(fig, fullfile(here, [name '.eps']), 'Resolution', 600);
    savefig(fig, fullfile(here, [name '.fig']));
    fprintf(['%s: crack at %.4g s, W = %.1f Gc*A there; at %.3g s: E_pot/W = %.3f, ' ...
             'E_kin/W = %.3f, sum = %.5f, missing = %.4f Gc*A\n'], name, e.t(kc), ...
            e.W(kc) / e.Gc, e.t(k1), e.U(k1) / e.W(k1), e.K(k1) / e.W(k1), ...
            (e.U(k1) + e.K(k1)) / e.W(k1), miss(k1));
end
