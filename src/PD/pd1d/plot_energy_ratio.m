% (U + K) over the work W and over the energy at the crack
clear; close all;
here = fileparts(mfilename('fullpath'));
addpath(here);
load(fullfile(here, 'single_crack_results.mat'), 'sc');
st = plot_style();

laws  = {'PMB', 'bilinear'};
names = {'PMB', 'Bilinear'};
cols  = {st.red, st.blue};
x_max = 1.4;  % time axis end, in units of the crack time

r = struct([]);
for j = 1:numel(laws)
    e  = sc(strcmp({sc.law}, laws{j}));
    E  = e.U + e.K;
    [~, kc] = max(e.U);
    r(j).x    = e.t / e.t(kc);
    r(j).toW  = E ./ e.W;
    r(j).toW(e.W < 0.01 * e.W(kc)) = NaN;  % skip t ~ 0
    r(j).toEc = E / E(kc);
    r(j).tc   = e.t(kc);
    k = find(r(j).x <= x_max, 1, 'last');
    r(j).endW  = r(j).toW(k);
    r(j).endEc = r(j).toEc(k);
    fprintf(['%-8s: crack at %.4g s; at t = %.2f t_c: (U+K)/W = %.5f (%.2f %% lost), ' ...
             '(U+K)/E_c = %.5f; missing energy W - U - K = %.4f Gc (end of run: %.4f Gc)\n'], ...
            names{j}, r(j).tc, x_max, r(j).endW, 100 * (1 - r(j).endW), r(j).endEc, ...
            (e.W(k) - E(k)) / e.Gc, (e.W(end) - E(end)) / e.Gc);
end

ratios = {'toW',  '$(E_{pot} + E_{kin}) / W$',   'energy_ratio_W',  [0.85 1.02]
          'toEc', '$(E_{pot} + E_{kin}) / E_c$', 'energy_ratio_Ec', [0 1.1]};
for q = 1:size(ratios, 1)
    fig = figure('Units', 'centimeters', 'Position', [2 2 st.fig_size_cm], 'Color', 'w');
    theme(fig, 'light');  % R2026a exports dark otherwise
    ax  = axes(fig);  hold(ax, 'on');
    yline(ax, 1, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1, 'HandleVisibility', 'off');
    xline(ax, 1, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1, 'HandleVisibility', 'off');
    for j = 1:numel(laws)
        y = r(j).(ratios{q, 1});
        if q == 1
            lab = sprintf('%s: %.1f\\,\\%% lost', names{j}, 100 * (1 - r(j).endW));
        else
            lab = names{j};
        end
        plot(ax, r(j).x, y, '-', 'Color', cols{j}, 'LineWidth', 2, 'DisplayName', lab);
    end
    set(ax, st.axes{:});
    xlim(ax, [0 x_max]);  ylim(ax, ratios{q, 4});
    xlabel(ax, '$t / t_c$', 'Interpreter', 'latex');
    ylabel(ax, ratios{q, 2}, 'Interpreter', 'latex');
    legend(ax, 'Interpreter', 'latex', 'Location', 'southwest', 'Box', 'on');

    exportgraphics(fig, fullfile(here, [ratios{q, 3} '.png']), 'Resolution', 300);
    exportgraphics(fig, fullfile(here, [ratios{q, 3} '.eps']), 'Resolution', 600);
    savefig(fig, fullfile(here, [ratios{q, 3} '.fig']));
end
