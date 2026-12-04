function [x, info] = demo_cno_smm(options)
%DEMO_CNO_SMM Return the recovered signal x and diagnostics info using optional solver settings.
if nargin < 1
    options = struct();
end
root = fileparts(mfilename('fullpath'));
filename = fullfile(root, 'data', 'trial1_n300_m50_k10_ill_conditioned.mat');
[x, info] = recover_dataset(filename, options);
end
