function [nfrag, xcut, sizes, stats] = pd1d_fragments(m, act, min_size)
% counts fragments: a gap is a cut when no intact bond crosses it

if nargin < 3 || isempty(min_size)
    min_size = [];
    if isfield(m, 'p') && isfield(m.p, 'frag') && isfield(m.p.frag, 'min_size')
        min_size = m.p.frag.min_size;
    end
    if isempty(min_size)
        min_size = m.delta;
    end
end

% intact bonds crossing each gap
N   = m.Nint;
sel = act(:) & m.bond.intBond;

li = m.bond.bi(sel) - m.nbnd;
lj = m.bond.bj(sel) - m.nbnd;

if isempty(li)
    d = zeros(N, 1);
else
    o = ones(numel(li), 1);
    d = accumarray(li, o, [N 1]) - accumarray(lj, o, [N 1]);
end
cover = cumsum(d);

% cuts
kraw = find(cover(1:N-1) == 0);

xg   = m.X(m.nbnd + (1:N));
xraw = 0.5 * (xg(kraw) + xg(kraw + 1));
xraw = xraw(:);

% merged count: drop cuts closer than min_size
if min_size > 0 && ~isempty(xraw)
    keep = false(numel(xraw), 1);
    last = 0;
    for a = 1:numel(xraw)
        if xraw(a) - last >= min_size
            keep(a) = true;
            last    = xraw(a);
        end
    end
    xcut = xraw(keep);
    while ~isempty(xcut) && (m.L - xcut(end)) < min_size
        xcut(end) = [];
    end
else
    xcut = xraw;
end

nfrag = numel(xcut) + 1;

if nargout > 2
    sizes = diff([0; xcut; m.L]);
end
% unmerged count: every separated piece
if nargout > 3
    sraw = diff([0; xraw; m.L]);
    stats.nraw        = numel(xraw) + 1;
    stats.xcut_raw    = xraw;
    stats.debris_frac = sum(sraw(sraw < min_size)) / m.L;
    stats.min_size    = min_size;
end

end
