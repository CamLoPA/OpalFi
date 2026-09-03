function csi_packets = load_widar_intel5300(filename)
%LOAD_WIDAR_INTEL5300 Read valid packets as [time,30 subcarriers,3 antennas].

if exist('read_bf_file', 'file') ~= 2 || exist('get_scaled_csi', 'file') ~= 2
    error('M6Widar:MissingCSITool', ...
        'Add read_bf_file.m and get_scaled_csi.m to the MATLAB path.');
end

trace = read_bf_file(filename);
packets = cell(length(trace), 1);
valid = 0;
for index = 1:length(trace)
    entry = trace{index};
    if ~isstruct(entry) || isempty(entry)
        continue;
    end
    try
        scaled = squeeze(get_scaled_csi(entry));
        if isequal(size(scaled), [3 30])
            sample = scaled.';
        elseif isequal(size(scaled), [30 3])
            sample = scaled;
        else
            error('M6Widar:PacketShape', 'Unexpected scaled CSI shape %s.', ...
                mat2str(size(scaled)));
        end
        if all(isfinite(sample(:)))
            valid = valid + 1;
            packets{valid} = sample;
        end
    catch packet_error
        warning('M6Widar:SkippedPacket', 'Skipped packet %d in %s: %s', ...
            index, filename, packet_error.message);
    end
end

if valid == 0
    error('M6Widar:NoPackets', 'No valid CSI packets in %s.', filename);
end
csi_packets = zeros(valid, 30, 3, 'like', packets{1});
for index = 1:valid
    csi_packets(index, :, :) = packets{index};
end
end

