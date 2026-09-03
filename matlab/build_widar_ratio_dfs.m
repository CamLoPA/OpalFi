function csiadata = build_widar_ratio_dfs(csi, sample_rate_hz, output_width)
%BUILD_WIDAR_RATIO_DFS Create 60 AP rows and 121 signed-DFS rows.

if nargin < 2 || isempty(sample_rate_hz)
    sample_rate_hz = 1000;
end
if nargin < 3 || isempty(output_width)
    output_width = 224;
end
if size(csi, 2) ~= 30 || size(csi, 3) ~= 3
    error('M6Widar:BadCSIShape', 'Expected [time,30,3], got %s.', mat2str(size(csi)));
end
if size(csi, 1) < 257
    error('M6Widar:TooFewPackets', 'At least 257 packets are required for the STFT.');
end

flat = reshape(csi, size(csi, 1), 90);
amplitude = abs(flat);
mean_amplitude = mean(amplitude, 1, 'omitnan');
std_amplitude = std(amplitude, 0, 1, 'omitnan');
stability = mean_amplitude ./ max(std_amplitude, eps);
antenna_score = mean(reshape(stability, 30, 3), 1, 'omitnan');
[~, stable_antenna] = max(antenna_score);
dynamic_scores = antenna_score;
dynamic_scores(stable_antenna) = inf;
[~, dynamic_antenna] = min(dynamic_scores);

stable_block = (stable_antenna - 1) * 30 + (1:30);
dynamic_block = (dynamic_antenna - 1) * 30 + (1:30);
ratio = flat(:, stable_block) ./ guarded_denominator(flat(:, dynamic_block));
amplitude_map = resize_time(normalize_map(abs(ratio).'), output_width);
phase_map = resize_time(mod(angle(ratio).' + pi, 2 * pi) / (2 * pi), output_width);

reference = repmat(flat(:, stable_block), 1, 3);
adjusted = zeros(size(flat), 'like', flat);
alpha_sum = 0;
for column = 1:size(flat, 2)
    trace_amplitude = abs(flat(:, column));
    positive = trace_amplitude(trace_amplitude > 0 & isfinite(trace_amplitude));
    alpha = 0;
    if ~isempty(positive)
        alpha = min(positive);
    end
    alpha_sum = alpha_sum + alpha;
    adjusted(:, column) = abs(trace_amplitude - alpha) .* exp(1j * angle(flat(:, column)));
end
beta = 1000 * alpha_sum / 90;
adjusted_reference = (abs(reference) + beta) .* exp(1j * angle(reference));
conjugate_product = adjusted .* conj(adjusted_reference);
keep = true(1, 90);
keep(stable_block) = false;
conjugate_product = conjugate_product(:, keep);

half_rate = sample_rate_hz / 2;
[low_b, low_a] = butter(6, 60 / half_rate, 'low');
[high_b, high_a] = butter(3, 2 / half_rate, 'high');
for column = 1:size(conjugate_product, 2)
    filtered = filter(low_b, low_a, conjugate_product(:, column));
    conjugate_product(:, column) = filter(high_b, high_a, filtered);
end

conjugate_product = conjugate_product - mean(conjugate_product, 1);
[left_vectors, singular_values, ~] = svd(conjugate_product, 'econ');
principal_trace = left_vectors(:, 1) * singular_values(1, 1);

window_length = round(sample_rate_hz / 4 + 1);
if mod(window_length, 2) == 0
    window_length = window_length + 1;
end
window = gausswin(window_length);
[spectrum, frequencies] = spectrogram(principal_trace, window, window_length - 1, ...
    sample_rate_hz, sample_rate_hz, 'centered');
selected = frequencies >= -60 & frequencies <= 60;
dfs = abs(spectrum(selected, :));
dfs = dfs ./ max(sum(dfs, 1), eps);
if size(dfs, 1) ~= 121
    error('M6Widar:BadDFSRows', 'Expected 121 DFS rows, got %d.', size(dfs, 1));
end
dfs = resize_time(dfs, output_width);
dfs = dfs ./ max(sum(dfs, 1), eps);
csiadata = single([amplitude_map; phase_map; dfs]);

if ~isequal(size(csiadata), [181 output_width]) || any(~isfinite(csiadata(:)))
    error('M6Widar:BadOutput', 'Invalid output shape or values: %s.', mat2str(size(csiadata)));
end
end


function safe = guarded_denominator(value)
safe = value;
small = abs(safe) < 1e-9;
safe(small) = 1e-9 .* exp(1j * angle(safe(small)));
end


function result = normalize_map(value)
minimum = min(value(:));
maximum = max(value(:));
if maximum > minimum
    result = (value - minimum) ./ (maximum - minimum);
else
    result = zeros(size(value), 'like', value);
end
end


function result = resize_time(value, output_width)
if size(value, 2) == output_width
    result = value;
else
    result = imresize(value, [size(value, 1), output_width], 'bilinear');
end
end

