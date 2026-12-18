function st = plot_style()
% colours, fonts and markers shared by the figures

st.blue = [0 51 141] / 255;   % bilinear
st.red  = [218 41 28] / 255;  % PMB
st.grey = [0.5 0.5 0.5];

st.marker_size = 7;
st.data_line   = 1.2;
st.font_name   = 'Times';
st.font_size   = 16;
st.axes_line   = 1.5;
st.fig_size_cm = [16.0 11.5];        % one panel [cm]
st.fig_size_tiled_cm = [32.0 11.5];  % two panels side by side

% axis labels
st.sbar = '$\bar{S}$';
st.xbar = '$\bar{x}$';
st.ebar = '$\overline{\dot{\varepsilon}}$';
st.ebar_is = @(v) ['$\overline{\dot{\varepsilon}} = ' num2str(v) '$'];

% apply with set(ax, st.axes{:})
st.axes = {'FontName', st.font_name, 'FontSize', st.font_size, ...
           'LineWidth', st.axes_line, 'Box', 'on', 'GridLineStyle', '-.', ...
           'XGrid', 'off', 'YGrid', 'off', 'XMinorGrid', 'off', 'YMinorGrid', 'off', ...
           'TickLabelInterpreter', 'latex'};

% series: colour = law, marker = kernel (k1 constant, k2 conical)
st.bilinear.C2 = struct('Color', st.blue, 'Marker', 'o', 'Face', st.blue, ...
                        'Name', 'Bilinear, k1');
st.bilinear.L2 = struct('Color', st.blue, 'Marker', 's', 'Face', 'w', ...
                        'Name', 'Bilinear, k2');
st.PMB.C2      = struct('Color', st.red,  'Marker', 'o', 'Face', st.red, ...
                        'Name', 'PMB, k1');
st.PMB.L2      = struct('Color', st.red,  'Marker', 's', 'Face', 'w', ...
                        'Name', 'PMB, k2');

% theory lines
st.zmr   = {'-',  'Color', 'k', 'LineWidth', 2};
st.grady = {'-.', 'Color', st.grey, 'LineWidth', 2};
end
