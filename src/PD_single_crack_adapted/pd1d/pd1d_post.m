function fh = pd1d_post(p, m, res, name, savepath)
% quick-look figure of one run

if nargin < 4 || isempty(name), name = 'pd1d'; end
if nargin < 5, savepath = ''; end

x    = res.x * 1e3;
t_us = res.t * 1e6;
elastic = strcmpi(p.damage.model, 'none');

fh = figure('Name', name, 'Position', [60 60 1500 900], 'Color', 'w');
tl = tiledlayout(fh, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
if elastic
    uex = exact_u(p, m, res.t(end), res.x);
    plot(x, res.U(:,end)*1e6, 'b-', 'LineWidth', 1.6); hold on;
    xlabel('x  [mm]'); ylabel('u  [\mum]');
    if all(isfinite(uex))
        plot(x, uex*1e6, 'r--', 'LineWidth', 1.4);
        title(sprintf('u(x) at t_{end}   (max err %.2e m)', max(abs(res.U(:,end)-uex))));
        legend('PD', 'exact', 'Location', 'best');
    else
        title(sprintf('u(x) at t = %.2f \\mus', t_us(end)));
    end
    grid on;
else
    plot(x, res.PHI(:,end), 'r.', 'MarkerSize', 4);
    xlabel('x  [mm]'); ylabel('\phi');
    title(sprintf('Damage at t = %.2f \\mus', t_us(end)));
    ylim([0 1.05]); grid on;
end

nexttile;
if elastic
    vex = exact_v(p, m, res.x);
    plot(x, res.V(:,end), 'b-', 'LineWidth', 1.6); hold on;
    xlabel('x  [mm]'); ylabel('v  [m/s]');
    if all(isfinite(vex))
        plot(x, vex, 'r--', 'LineWidth', 1.4);
        legend('PD','exact','Location','best');
    end
    title('Velocity at t_{end}'); grid on;
else
    imagesc(x, t_us, res.PHI'); set(gca, 'YDir', 'normal');
    colormap(gca, hot); clim([0 1]); colorbar;
    xlabel('x  [mm]'); ylabel('t  [\mus]'); title('\phi(x,t)');
end

nexttile;
% displacement snapshots
nsh = min(6, size(res.U, 2));
ksh = round(linspace(1, size(res.U,2), nsh));
cm  = parula(nsh); hold on;
for q = 1:nsh
    plot(x, res.U(:,ksh(q))*1e6, '-', 'Color', cm(q,:), 'LineWidth', 1.3, ...
         'DisplayName', sprintf('%.2f \\mus', t_us(ksh(q))));
end
xlabel('x  [mm]'); ylabel('u  [\mum]'); title('Displacement snapshots');
legend('Location','northwest','FontSize',7); grid on; hold off;

nexttile;
% velocity field
imagesc(x, t_us, res.V'); set(gca, 'YDir', 'normal');
colormap(gca, parula); colorbar;
xlabel('x  [mm]'); ylabel('t  [\mus]'); title('v(x,t)  [m/s]');

nexttile;
% fragment count
plot(t_us, res.nfrag, 'b-', 'LineWidth', 2); hold on;
plot(t_us, res.nfrag_raw, 'g:', 'LineWidth', 1.4);
plot(t_us, res.nfrag_phi, 'r--', 'LineWidth', 1.2);
xlabel('t  [\mus]'); ylabel('N_{fragments}');
title(sprintf('Fragment count  (debris %.1f%% of bar)', 100*res.debris(end)));
grid on;
legend('merged (>= \delta)', 'raw cuts (mesh dependent)', ...
       sprintf('legacy \\phi \\geq %.2f', p.frag.phi_thresh), ...
       'Location','northwest','FontSize',8);

nexttile;
% fragment sizes
sz = res.frag_sizes{end};
if numel(sz) > 1
    histogram(sz*1e3, max(5, round(sqrt(numel(sz)))), 'FaceColor', [.2 .4 .8]);
    hold on;
    sg = grady_size(p);
    xline(sg*1e3, 'r--', 'LineWidth', 2, 'Label', 'Grady');
    xline(mean(sz)*1e3, 'k-', 'LineWidth', 1.5, 'Label', 'mean');
    xlabel('fragment size  [mm]'); ylabel('count');
    title(sprintf('%d fragments, mean %.3f mm  (PD/Grady = %.2f)', ...
          numel(sz), mean(sz)*1e3, mean(sz)/sg));
else
    text(0.5, 0.5, 'bar did not fragment', 'HorizontalAlignment','center');
    axis off; title('Fragment sizes');
end
grid on;

nexttile([1 2]);
% energies
plot(t_us, res.KE, 'b-', 'LineWidth', 1.5); hold on;
plot(t_us, res.SE, 'g-', 'LineWidth', 1.5);
plot(t_us, res.DISS, 'r-', 'LineWidth', 1.5);
plot(t_us, res.WEXT, 'k--', 'LineWidth', 1.5);
plot(t_us, res.KE + res.SE + res.DISS, 'm-', 'LineWidth', 1.0);
xlabel('t  [\mus]'); ylabel('energy  [J]');
title(sprintf('Energy balance   (relative drift %.2e)', res.chk.energy_drift));
legend('KE','strain','dissipated','W_{ext}','KE+SE+D','Location','northwest','FontSize',8);
grid on;

nexttile;
% energy residual
semilogy(t_us, abs(res.chk.energy_res) + eps, 'k-', 'LineWidth', 1.4);
xlabel('t  [\mus]'); ylabel('|residual|  [J]');
title('Energy residual  (KE+SE+D-E_0-W_{ext})'); grid on;

title(tl, sprintf('%s   |   %s damage, %s loading, edot = %.3g s^{-1}, ndivx = %d', ...
      name, p.damage.model, p.load.mode, p.load.edot, p.geom.ndivx), ...
      'FontWeight', 'bold');

% save
if ~isempty(savepath)
    [pd,nm,~] = fileparts(savepath);
    if isempty(pd), pd = '.'; end
    if ~exist(pd,'dir'), mkdir(pd); end
    savefig(fh,        fullfile(pd,[nm '.fig']));
    exportgraphics(fh, fullfile(pd,[nm '.png']), 'Resolution', 150);
end

end

function u = exact_u(p, m, t, x)
% exact elastic solution
switch lower(p.load.mode)
    case 'strainrate', u = p.load.edot * (x - m.L/2) * t;
    otherwise,         u = nan(size(x));
end
end

function v = exact_v(p, m, x)
switch lower(p.load.mode)
    case 'strainrate', v = p.load.edot * (x - m.L/2);
    otherwise,         v = nan(size(x));
end
end

function s = grady_size(p)
s = (24 * p.material.G0 / (p.material.rho * p.load.edot^2))^(1/3);
end
