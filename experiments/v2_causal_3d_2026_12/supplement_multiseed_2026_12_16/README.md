# Supplementary multi-seed validation results (val7 only)

This public folder contains only the eight benchmark_result.json files for the additional seed-123 and seed-2026 runs of LSTM, Transformer, Conformer, and ST-GCN. Training checkpoints are intentionally excluded.

Together with the seed-42 architecture results, the existing three-seed GRU summaries, and the three TCN M1 evaluation summaries, these files support the six-backbone three-seed val7 summary in ../export/val7_multiseed_summary.json. All entries use strict event matching (tol=0) on val7 only. No additional official test52 evaluation was performed for these supplementary runs.
