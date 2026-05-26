# Future Options For Radio-Cube MAE Preprocessing

## Short Diagnosis

The current result does not mean that masked autoencoders are conceptually wrong for radio cubes. It means the current learning problem makes a zero-like prediction too competitive.

The main reason is not normalization by itself. The problem is the combination of:

- per-cube zero-mean normalization
- zero padding
- no valid-voxel mask in the loss
- small training data
- reconstruction over background-heavy radio cubes
- a 3D cube setup rather than the intended 4D time-aware setup

In MAE literature, normalization is common. The original MAE paper uses pixel reconstruction with MSE and reports that normalized reconstruction targets can help representation learning. VideoMAE-style spatiotemporal MAEs also reconstruct pixel values from masked spacetime patches. So the literature does not point against normalization. It points against letting trivial values dominate the reconstruction objective.

Useful references:

- He et al., "Masked Autoencoders Are Scalable Vision Learners": https://arxiv.org/abs/2111.06377
- Feichtenhofer et al., "Masked Autoencoders As Spatiotemporal Learners": https://papers.nips.cc/paper_files/paper/2022/hash/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf
- ORION-B radio line cube denoising with autoencoders: https://arxiv.org/abs/2307.13009
- Radio astronomy foundation/self-supervised learning example: https://academic.oup.com/rasti/article/3/1/19/7491070

## Better Options Than Zero Padding

### 1. Valid-Voxel Loss Mask

Keep padding if needed, but never include padded voxels in the reconstruction loss.

Implementation idea:

- Dataset returns `x` and `valid_mask`.
- `valid_mask = 1` for real FITS voxels.
- `valid_mask = 0` for padded voxels.
- Patchify both `x` and `valid_mask`.
- MAE loss is applied only where both `mae_mask == 1` and `valid_patch_mask == 1`.

This is probably the highest-priority fix.

Pros:

- Minimal architecture change.
- Keeps batching simple.
- Stops the model being rewarded for predicting padded zeros.

Cons:

- Still wastes compute on padding.
- Needs careful patch-level masking.

### 2. Crop Only Real Regions

Instead of padding small cubes up to `64 x 128 x 128`, crop subcubes only from available real data.

For cubes smaller than the target size, either skip them or use a smaller target size.

Pros:

- No artificial zero regions.
- Cleaner reconstruction objective.

Cons:

- You lose some small cubes unless you support variable sizes.
- Random crops may still mostly contain empty sky unless guided by signal.

### 3. Signal-Aware Cropping

Choose crops around high-emission or high-variance regions.

Possible crop samplers:

- sample near voxels above `k * noise_sigma`
- sample around local maxima
- sample from regions with high spectral variance
- sample a mix of signal crops and background crops

For radio cubes, this is likely much better than fully random cropping.

Pros:

- The model sees astrophysically meaningful structure more often.
- Reduces the "background predicts background" failure mode.

Cons:

- May bias the learned representation toward bright structures.
- Needs a noise/statistics estimate per cube.

### 4. Patch Filtering

Do not train on patches that are mostly padding or mostly empty background.

Example rule:

- discard patches where valid fraction is below 80%
- downweight patches where signal-to-noise is very low
- keep some background patches, but not enough to dominate training

Pros:

- Directly targets the loss problem.
- Easy to add after patchification.

Cons:

- If too aggressive, the model may not learn realistic background/noise.

### 5. Variable-Size Batches With Attention Masks

Allow each cube to have its own number of patches, and use attention masks or packed sequences.

Pros:

- Avoids padding the physical cube.
- More faithful to FITS data with heterogeneous shapes.

Cons:

- More engineering complexity.
- Transformer batching becomes less convenient.

### 6. Resize/Resample Instead Of Pad

Resample all cubes to a standard spatial and spectral grid.

For radio cubes, this should be done carefully:

- align frequency/velocity axes physically
- preserve flux conventions
- avoid smearing narrow spectral lines
- record beam and channel metadata

Pros:

- Simple fixed tensor shapes.
- No padding loss issue.

Cons:

- Can distort line profiles.
- May hide real instrumental differences.

### 7. Smaller Training Shape

Use a target shape that fits most cubes without much padding, such as `32 x 64 x 64` or `40 x 96 x 96`.

Pros:

- Less padding.
- Faster training.
- More crops per cube.

Cons:

- Less global context.
- May miss extended emission.

### 8. Multi-Scale Training

Train with several crop sizes.

Examples:

- small local crops for spectral/spatial detail
- larger crops for morphology
- full-cube or coarse crops for global context

Pros:

- Better representation learning.
- Reduces dependence on one arbitrary crop size.

Cons:

- More complicated batching and positional encoding.

### 9. Use Physical Masks From FITS/Ancillary Data

If available, use masks for:

- valid observing footprint
- primary beam coverage
- known bad channels
- NaN/invalid regions
- source masks
- noise maps

Pros:

- Radio-aware and scientifically cleaner.
- Lets the loss ignore invalid measurement regions.

Cons:

- Requires consistent metadata handling.

### 10. Replace Padding Value With A Learned Mask Token

Instead of padding with numeric zero, fill outside-cube regions with a special learned value or separate channel.

Better version:

- input channel 1: normalized intensity
- input channel 2: valid-data indicator

Pros:

- Model can distinguish "true zero-ish sky" from "not observed".

Cons:

- Still needs the loss to ignore invalid target voxels.

### 11. Use Noise-Aware Targets

Train the model to reconstruct signal relative to estimated local noise.

Options:

- target = intensity / local RMS
- predict both reconstruction and uncertainty
- weight loss by inverse noise variance

Pros:

- More radio-astronomy aware.
- Prevents high-noise regions from dominating.

Cons:

- Requires reliable noise estimation.

### 12. Spectral-Line-Aware Windows

Instead of arbitrary frequency crops, crop around known lines or high spectral activity.

Examples:

- CO lines
- HI windows
- user-defined rest-frequency windows shifted by redshift/velocity

Pros:

- Aligns with scientific objective.
- Makes reconstruction less dominated by empty channels.

Cons:

- Less general if you want a broad foundation model.

### 13. 4D Temporal Cubes

Move from `(F, H, W)` to `(T, F, H, W)` once the 3D pipeline is healthy.

Options:

- patch shape `(pT, pF, pH, pW)`
- random spacetime masking
- mask entire time slices sometimes
- predict future/previous time step as an auxiliary task

Pros:

- Matches the project concept.
- Learns temporal continuity instead of only static reconstruction.

Cons:

- Needs genuinely aligned time sequences.
- Much more data hungry.

## Normalization Options

### A. Keep Per-Cube Standardization, But Fix Padding/Loss

This is the simplest next step.

Use:

```text
x = (x - cube_mean) / cube_std
```

But:

- compute mean/std only over valid real voxels
- pad after normalization, but track valid mask
- ignore padded voxels in loss

This is probably the best immediate choice.

### B. Robust Normalization

Use median and robust scale instead of mean/std.

Examples:

```text
x = (x - median) / MAD
x = (x - median) / IQR
x = (x - background_median) / noise_sigma
```

Pros:

- Less sensitive to bright emission peaks.
- Often better for sparse astronomical data.

Cons:

- Needs careful handling of mostly empty cubes.

### C. Noise-Sigma Normalization

Normalize by estimated background RMS.

```text
x = (x - background_level) / sigma_noise
```

This is attractive for radio data because signal-to-noise is physically meaningful.

Pros:

- Makes values comparable across cubes.
- Keeps weak/strong detections interpretable.

Cons:

- Bad noise estimates can hurt training.

### D. Dataset-Level Normalization

Compute global mean/std over the training set and apply that to all cubes.

Pros:

- Preserves relative brightness differences between cubes better than per-cube normalization.

Cons:

- Can be unstable with tiny datasets.
- Bright outlier cubes can dominate.

### E. Log Or Asinh Compression

Use a transform before standardization.

Examples:

```text
x = asinh(x / scale)
x = sign(x) * log1p(abs(x) / scale)
```

Pros:

- Handles large dynamic range.
- Commonly useful for astronomical intensities.

Cons:

- Can alter noise statistics.
- Needs inverse-transform thinking if physical reconstruction matters.

### F. Patch-Normalized Reconstruction Target

MAE literature often considers normalizing reconstruction targets at patch level.

For radio cubes, this could mean:

- input uses cube/noise normalization
- target loss uses patch-normalized values
- optionally also predict patch mean and scale

Pros:

- Forces model to learn structure rather than absolute offsets.

Cons:

- May remove physically important flux information unless auxiliary targets recover it.

### G. Multi-Channel Normalization Metadata

Give the model extra channels or side metadata:

- normalized intensity
- valid-data mask
- local RMS/noise
- beam/channel metadata
- frequency or velocity coordinate

Pros:

- Helps the model distinguish physics from preprocessing artifacts.

Cons:

- More code and data bookkeeping.

## Baselines To Add Before Judging The Model

The current zero baseline is useful, but incomplete.

Add these:

- zero baseline
- per-cube mean baseline
- local neighbor interpolation baseline
- spectral interpolation baseline
- spatial blur/inpainting baseline
- visible-patch nearest-neighbor baseline
- simple 3D CNN autoencoder
- small U-Net

For a radio-cube MAE to be promising, it should beat at least zero, mean, and simple local interpolation on masked valid voxels.

## Recommended Roadmap

### Stage 1: Fix The Evaluation Problem

- Add valid-voxel masks.
- Stop including padded voxels in loss.
- Fix FITS axis handling.
- Remove duplicate normalization.
- Report model MSE versus zero/mean/interpolation only over valid masked voxels.

### Stage 2: Improve Sampling

- Use signal-aware crops.
- Reduce target shape if padding is common.
- Keep a controlled fraction of background crops.
- Track crop metadata.

### Stage 3: Improve Radio Awareness

- Estimate noise sigma.
- Normalize by valid background/noise statistics.
- Add valid-mask input channel.
- Add frequency/velocity coordinate embeddings.

### Stage 4: Scale Data

- Increase from tens of cubes to hundreds/thousands.
- Use augmentations that preserve radio physics.
- Avoid augmentations that invent unrealistic spectral behavior.

### Stage 5: Move To Temporal MAE

- Build true `(T, F, H, W)` examples.
- Use spacetime patches.
- Mask across time, frequency, and spatial axes.
- Add future-step or time-index auxiliary objectives only after reconstruction is working.

## Bottom Line

The literature does not say "do not normalize." It says reconstruction targets are often normalized, and MAEs can work well with normalized pixel/voxel targets.

For this project, the dangerous part is not normalization alone. The dangerous part is making zero mean "average real sky" and also using zero as "not observed/padded", then asking MSE to judge both as if they were the same kind of target.

The first serious fix should be: keep normalization, but add a valid-data mask and remove padded/background-dominated regions from the main reconstruction loss.
