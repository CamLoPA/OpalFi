% Synthetic smoke test for the complete MATLAB feature builder.
rng(7);
sample_rate_hz = 1000;
packets = 512;
time = (0:packets - 1).' / sample_rate_hz;
csi = complex(zeros(packets, 30, 3));
for subcarrier = 1:30
    phase_offset = 0.03 * subcarrier;
    stable = (1.0 + 0.005 * randn(packets, 1)) .* ...
        exp(1j * (phase_offset + 0.02 * randn(packets, 1)));
    moving = (0.8 + 0.12 * sin(2 * pi * 7 * time + phase_offset)) .* ...
        exp(1j * (phase_offset + 0.8 * sin(2 * pi * 11 * time)));
    auxiliary = (0.9 + 0.04 * sin(2 * pi * 4 * time)) .* ...
        exp(1j * (phase_offset + 0.2 * sin(2 * pi * 5 * time)));
    csi(:, subcarrier, 1) = stable;
    csi(:, subcarrier, 2) = moving;
    csi(:, subcarrier, 3) = auxiliary;
end

result = build_widar_ratio_dfs(csi, sample_rate_hz, 224);
assert(isa(result, 'single'));
assert(isequal(size(result), [181 224]));
assert(all(isfinite(result(:))));
assert(all(result(31:60, :) >= 0, 'all'));
assert(all(result(31:60, :) <= 1, 'all'));
assert(all(result(61:181, :) >= 0, 'all'));
dfs_mass = sum(result(61:181, :), 1);
assert(max(abs(dfs_mass - 1)) < 1e-4);
disp('MATLAB Widar preprocessing smoke test passed.');

