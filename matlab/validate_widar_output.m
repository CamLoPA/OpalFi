function report = validate_widar_output(output_root)
%VALIDATE_WIDAR_OUTPUT Check filenames, variables, shapes, ranges, and values.

files = dir(fullfile(output_root, '**', '*.mat'));
checked = 0;
for index = 1:length(files)
    if isempty(regexp(files(index).name, '^\d+-\d+-\d+-\d+-\d+-\d+\.mat$', 'once'))
        continue;
    end
    path = fullfile(files(index).folder, files(index).name);
    payload = load(path, 'csiadata');
    if ~isfield(payload, 'csiadata')
        error('M6Widar:MissingVariable', '%s does not contain csiadata.', path);
    end
    value = payload.csiadata;
    if ~isequal(size(value), [181 224]) || any(~isfinite(value(:)))
        error('M6Widar:InvalidMatrix', 'Invalid csiadata in %s.', path);
    end
    phase = value(31:60, :);
    if min(phase(:)) < -1e-6 || max(phase(:)) > 1 + 1e-6
        error('M6Widar:PhaseRange', 'Phase rows are outside [0,1] in %s.', path);
    end
    if any(value(61:181, :) < -1e-6, 'all')
        error('M6Widar:DFSRange', 'DFS contains negative values in %s.', path);
    end
    checked = checked + 1;
end
if checked == 0
    error('M6Widar:NoOutput', 'No precomputed Widar files found in %s.', output_root);
end
report = struct('checked', checked, 'valid', true);
fprintf('Validated %d precomputed Widar files.\n', checked);
end

