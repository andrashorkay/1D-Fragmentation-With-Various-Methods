function [K, Kc, Kd] = pd1d_gfactor(p, delta, dx, L0, wb, facb)
% geometric factor of the kernel, for the Gc calibration

n = p.kernel.n;
switch lower(p.kernel.profile)
    case 'constant', wfun = @(x) ones(size(x));
    case 'conical',  wfun = @(x) max(0, 1 - x / delta);
    otherwise
        error('pd1d:kernel', 'Unknown kernel profile "%s".', p.kernel.profile);
end

% continuum value
N  = 20001;
xi = linspace(0, delta, N)';
g  = wfun(xi) .* xi.^(2 - n);
Gc = cumtrapz(xi, g);
Kc = trapz(xi, Gc(end) - Gc);

% discrete value: sum over the bonds crossing a plane
if nargin >= 3 && ~isempty(dx)
    if nargin >= 5 && ~isempty(L0) && ~isempty(wb)
        kk = round(L0 / dx);
        [ku, ia] = unique(kk);
        Kd = dx^(4-n) * sum( double(ku).^(3-n) .* wb(ia) .* facb(ia) );
    else
        radij = dx / 2;
        kmax  = floor((delta + radij)/dx + 1e-12);
        k     = (1:kmax)';
        L0k   = k * dx;
        fack  = pd1d_volcorr(L0k, delta, radij);
        wk    = wfun(L0k);
        keep  = (fack > 0) & (wk > 0);
        Kd = dx^(4-n) * sum( k(keep).^(3-n) .* wk(keep) .* fack(keep) );
    end
else
    Kd = Kc;
end

% which one to use
mode = 'discrete';
if isfield(p.kernel, 'gcal') && ~isempty(p.kernel.gcal), mode = lower(p.kernel.gcal); end
switch mode
    case 'discrete',  K = Kd;
    case 'continuum', K = Kc;
    otherwise, error('pd1d:gcal', 'Unknown kernel.gcal "%s".', mode);
end
end
