function output_file = preprocess_widar_sample(input_file, output_root, sample_rate_hz)
%PREPROCESS_WIDAR_SAMPLE Convert one raw Widar recording to csiadata.

if nargin < 3 || isempty(sample_rate_hz)
    sample_rate_hz = 1000;
end
[~, name, extension] = fileparts(input_file);
tokens = regexp([name extension], ...
    '^user(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-r(\d+)\.dat$', 'tokens', 'once');
if isempty(tokens)
    error('M6Widar:BadFilename', 'Unexpected raw filename: %s', input_file);
end
values = cellfun(@str2double, tokens);
output_name = sprintf('%d-%d-%d-%d-%d-%d.mat', values);
if ~exist(output_root, 'dir')
    mkdir(output_root);
end
output_file = fullfile(output_root, output_name);

csi_packets = load_widar_intel5300(input_file);
csiadata = build_widar_ratio_dfs(csi_packets, sample_rate_hz, 224);
preprocessing_metadata = struct( ...
    'sample_rate_hz', sample_rate_hz, ...
    'input_packets', size(csi_packets, 1), ...
    'output_shape', size(csiadata));
temporary_file = [tempname(output_root) '.mat'];
save(temporary_file, 'csiadata', 'preprocessing_metadata', '-v7');
movefile(temporary_file, output_file, 'f');
end

