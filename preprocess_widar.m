function csiadata = preprocess_widar(input_file, output_file)
if exist('read_bf_file','file') ~= 2 || exist('get_scaled_csi','file') ~= 2
    error('OpalFi:Intel5300','Add read_bf_file and get_scaled_csi to the MATLAB path.');
end
records = read_bf_file(input_file);
packets = cell(numel(records),1);
count = 0;
for i = 1:numel(records)
    if isempty(records{i}) || ~isstruct(records{i})
        continue;
    end
    try
        x = squeeze(get_scaled_csi(records{i}));
    catch
        continue;
    end
    if isequal(size(x),[3 30])
        x = x.';
    end
    if isequal(size(x),[30 3]) && all(isfinite(x(:)))
        count = count+1;
        packets{count} = x;
    end
end
if count == 0
    error('OpalFi:Packets','No valid Intel 5300 packets in the recording.');
end
csi = zeros(count,30,3,'like',packets{1});
for i = 1:count
    csi(i,:,:) = packets{i};
end
csiadata = build_ratio_dfs(csi,1000);
if nargin == 2
    if isfile(output_file)
        error('OpalFi:ExistingFile','Output already exists.');
    end
    save(output_file,'csiadata','-v7');
end
end
