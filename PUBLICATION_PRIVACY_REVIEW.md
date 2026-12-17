# Public Release Privacy Review

**Audit date:** 2026-12-17
**Audited directory:** public_github_release_2026_12_17 (this directory)

## Scope and release selection

This sanitized release directory is the selected source of truth for the GitHub Public repository. The previous release_bundle_public_2026_12_17 snapshot is archived outside the release tree before synchronization; both active release directories are then mirrored from this sanitized package. Only this directory is used as the Git repository root.

## Personal information and media checks

- The course report, its source, and report figures are excluded from the public release.
- No personal webcam video, face-containing webcam still, or personal demo recording is included.
- The public browser recorder smoke test uses Chromium's fake camera. Its result JSON has device identifiers removed and a generic output filename; no WebM/MP4 recording file is stored in this package.

## File and secret scans

The package was scanned for the following media/data/checkpoint extensions: MP4, WebM, MOV, AVI, JPG/JPEG, NPZ, PT/PTH, CKPT, SAFETENSORS, PEM, and KEY. None were found.

The package was also scanned for common private identifiers and secret patterns, including the student's name and student ID, private absolute home-directory paths, SSH private-key headers, GitHub token patterns, and Google API key patterns. No matches remain after removing local XeLaTeX build logs.

The 3D GLB animal models and browser runtime assets are application resources, not user data.

## Data and evaluation boundary

- No raw IPN Hand / IPN HandS videos or raw dataset files are distributed.
- No keypoint NPZ caches or PyTorch training checkpoints are distributed.
- The official test52 result artifacts are pre-existing frozen results. The additional multi-seed results are val7-only; no new test52 evaluation or tuning was performed for this release.
- The supplementary multi-seed directory contains only eight benchmark_result.json files, not model weights.

## Verification status

Python model/reliability smoke tests, JavaScript logic/gate tests, and the headless fake-camera browser recorder smoke test passed. The final SHA256SUMS.txt is regenerated after all package edits and is checked before publication.
