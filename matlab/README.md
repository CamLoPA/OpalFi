# MATLAB preprocessing

The MATLAB path converts Intel 5300 CSI packets into the matrix consumed by
the Python loader.

Required external functions:

- `read_bf_file`
- `get_scaled_csi`

Add their directory to the MATLAB path before calling
`preprocess_widar_dataset`.  The preprocessing code does not include or modify
those third-party functions.

For a raw file `user1-2-3-4-5-r2.dat`, the output is
`1-2-3-4-5-2.mat`.  This naming convention lets the Python loader synchronize
receiver links that belong to the same gesture event.

The processing stages are:

1. Scale and collect valid CSI packets into `[time, 30, 3]`.
2. Select stable and dynamic antenna streams from amplitude stability.
3. Construct CSI-ratio amplitude and wrapped phase maps.
4. Apply adjusted conjugate multiplication, 2--60 Hz filtering, and complex
   PCA.
5. Compute a centered STFT, retain -60--60 Hz, normalize every time slice,
   and resize the time axis to 224.

