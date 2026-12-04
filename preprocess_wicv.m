function csiadata = preprocess_wicv(input_file, output_file)
x = load(input_file,'data');
if ~isfield(x,'data') || ~isfield(x.data,'csi') || ~isfield(x.data,'timestamp')
    error('OpalFi:WiCV','Expected data.csi and data.timestamp.');
end
raw = x.data.csi;
timestamps = x.data.timestamp(:);
if numel(timestamps) ~= size(raw,1) || any(~isfinite(timestamps)) || any(diff(double(timestamps)) <= 0)
    error('OpalFi:Timestamp','Expected one increasing timestamp per packet.');
end
csi = complex(double(real(raw)),double(imag(raw)));
if size(csi,2) ~= 30 || size(csi,3) ~= 3 || any(~any(abs(csi) > 0,[1 2]),'all')
    error('OpalFi:WiCV','Expected three nonempty CSI antenna streams.');
end
csiadata = build_ratio_dfs(csi,876);
if nargin == 2
    if isfile(output_file)
        error('OpalFi:ExistingFile','Output already exists.');
    end
    save(output_file,'csiadata','-v7');
end
end
