function csiadata = build_ratio_dfs(csi, sample_rate_hz)
if size(csi,2) ~= 30 || size(csi,3) ~= 3 || size(csi,1) < 257 || any(~isfinite(csi(:)))
    error('OpalFi:CSI', 'Expected finite CSI with shape [T,30,3] and T >= 257.');
end
if ~isscalar(sample_rate_hz) || sample_rate_hz ~= floor(sample_rate_hz) || sample_rate_hz <= 120
    error('OpalFi:Rate', 'Expected an integer sample rate above 120 Hz.');
end

flat = reshape(csi, size(csi,1), 90);
amplitude = abs(flat);
stability = mean(amplitude,1,'omitnan') ./ max(std(amplitude,0,1,'omitnan'),eps);
antenna_score = mean(reshape(stability,30,3),1,'omitnan');
[~, stable] = max(antenna_score);
antenna_score(stable) = inf;
[~, dynamic] = min(antenna_score);
stable_block = (stable-1)*30 + (1:30);
dynamic_block = (dynamic-1)*30 + (1:30);
denominator = flat(:,dynamic_block);
small = abs(denominator) < 1e-9;
denominator(small) = 1e-9 .* exp(1j*angle(denominator(small)));
ratio = flat(:,stable_block) ./ denominator;
amplitude_map = resize_time(normalize_map(abs(ratio).'));
phase_map = resize_time(mod(angle(ratio).' + pi,2*pi)/(2*pi));

reference = repmat(flat(:,stable_block),1,3);
adjusted = zeros(size(flat),'like',flat);
alpha_sum = 0;
for i = 1:90
    a = abs(flat(:,i));
    positive = a(a > 0 & isfinite(a));
    alpha = 0;
    if ~isempty(positive)
        alpha = min(positive);
    end
    alpha_sum = alpha_sum + alpha;
    adjusted(:,i) = abs(a-alpha) .* exp(1j*angle(flat(:,i)));
end
beta = 1000 * alpha_sum / 90;
adjusted_reference = (abs(reference)+beta) .* exp(1j*angle(reference));
product = adjusted .* conj(adjusted_reference);
product(:,stable_block) = [];

half_rate = sample_rate_hz/2;
[lo_b,lo_a] = butter(6,60/half_rate,'low');
[hi_b,hi_a] = butter(3,2/half_rate,'high');
for i = 1:size(product,2)
    product(:,i) = filter(hi_b,hi_a,filter(lo_b,lo_a,product(:,i)));
end
product = product - mean(product,1);
[u,s,~] = svd(product,'econ');
principal = u(:,1)*s(1,1);
window_length = round(sample_rate_hz/4+1);
if mod(window_length,2) == 0
    window_length = window_length + 1;
end
if size(csi,1) < window_length
    error('OpalFi:Packets', 'The recording is shorter than the Doppler window.');
end
[spectrum, frequencies] = spectrogram(principal,gausswin(window_length),window_length-1, ...
    sample_rate_hz,sample_rate_hz,'centered');
dfs = abs(spectrum(frequencies >= -60 & frequencies <= 60,:));
dfs = dfs ./ max(sum(dfs,1),eps);
dfs = resize_time(dfs);
dfs = dfs ./ max(sum(dfs,1),eps);
csiadata = single([amplitude_map;phase_map;dfs]);
if ~isequal(size(csiadata),[181 224]) || any(~isfinite(csiadata(:)))
    error('OpalFi:Output','Expected a finite 181-by-224 AP/DFS matrix.');
end
end

function y = normalize_map(x)
lo = min(x(:));
hi = max(x(:));
if hi > lo
    y = (x-lo)/(hi-lo);
else
    y = zeros(size(x),'like',x);
end
end

function y = resize_time(x)
if size(x,2) == 224
    y = x;
else
    y = imresize(x,[size(x,1) 224],'bilinear');
end
end
