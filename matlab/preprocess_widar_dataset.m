function report = preprocess_widar_dataset(raw_root, output_root, varargin)
%PREPROCESS_WIDAR_DATASET Convert every matching raw Widar `.dat` file.

parser = inputParser;
addParameter(parser, 'SampleRateHz', 1000, @(x) isnumeric(x) && isscalar(x) && x > 120);
addParameter(parser, 'Overwrite', false, @(x) islogical(x) && isscalar(x));
parse(parser, varargin{:});
options = parser.Results;

files = dir(fullfile(raw_root, '**', '*.dat'));
converted = 0;
skipped = 0;
failed = strings(0, 1);
for index = 1:length(files)
    input_file = fullfile(files(index).folder, files(index).name);
    tokens = regexp(files(index).name, ...
        '^user(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-r(\d+)\.dat$', 'tokens', 'once');
    if isempty(tokens)
        continue;
    end
    values = cellfun(@str2double, tokens);
    output_file = fullfile(output_root, sprintf('%d-%d-%d-%d-%d-%d.mat', values));
    if exist(output_file, 'file') && ~options.Overwrite
        skipped = skipped + 1;
        continue;
    end
    try
        preprocess_widar_sample(input_file, output_root, options.SampleRateHz);
        converted = converted + 1;
    catch conversion_error
        failed(end + 1, 1) = string(input_file) + ": " + string(conversion_error.message); %#ok<AGROW>
    end
end
report = struct('matched', converted + skipped + length(failed), ...
    'converted', converted, 'skipped', skipped, 'failed', failed);
fprintf('Matched %d files: converted %d, skipped %d, failed %d.\n', ...
    report.matched, converted, skipped, length(failed));
if ~isempty(failed)
    error('M6Widar:ConversionFailures', '%d files failed conversion.', length(failed));
end
end

