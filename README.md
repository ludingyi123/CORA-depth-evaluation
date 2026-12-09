# CORA-depth-evaluation

Companion data and analysis code for *CORA: Context-Anchored Ordinal Relocation Attacks on Monocular Depth Estimation Models*. The two submitted CSVs contain the frame manifest and the final evaluation records. All quantitative tables and figures listed below can be reconstructed offline from these files once the plotting dependencies are installed. Table and figure numbers refer to the submitted manuscript and its supplement.

## Run the analysis

From the repository root, run the following command with Python 3. The table analysis uses only the Python standard library and prints the results to the terminal.

```sh
python -B analyze_cora.py
```

To render the quantitative figures, install the plotting dependencies and run the figure script. The tested environment used Python 3.12.10. NumPy handles resampling and arrays, Matplotlib draws the figures, and Pillow supports raster export. `requirements.txt` lists the tested versions.

```sh
python -m pip install -r requirements.txt
python -B generate_paper_figures_cora.py
```

The figure script prints the six bootstrap intervals and writes PDF, SVG, PNG and TIFF files to `outputs/`.

## Data and join keys

| File | Unit of observation | Fields and interpretation |
| --- | --- | --- |
| `CORA_Data_S1.csv` | One row per frame, 200 unique `sample_id` values across ten KITTI-MOTS sequences | `source_sequence` and `source_frame` preserve the original zero-padded identifiers. `target_id` and `reference_id` identify the objects. `diagnostic_subset` marks the fixed 100-frame subset. `common_eligible` marks the frames eligible for all three models in the main comparison. Both flags use `1` for membership. |
| `CORA_Data_S2.csv` | One row per run and frame, 3,900 records in 30 runs | The tuple `(model, variant, seed)` identifies a run. `eligible` and `reason` record inclusion or exclusion. Eligible rows contain `signed_margin`, `reference_error`, `structure_error`, `background_disturbance`, `margin_success` and `joint_success`. Excluded rows have blank outcomes. |

Join each S2 row to its single S1 row on `sample_id`. Keep identifiers as strings to retain leading zeros. Within S2, `(model, variant, seed, sample_id)` is unique. Each model has three 200-frame runs (`full` and two adapted baselines) and seven 100-frame diagnostic runs (pair-only, three random seeds and three constraint ablations). For a diagnostic comparison, select the `full` rows by matching the S1 IDs with `diagnostic_subset = 1`.

## Check the abstract and Table 1

Select the S2 rows with `variant = full` and `seed = 123`. For each model, collect the `sample_id` values with `eligible = 1`, then intersect the three sets. The script verifies that the intersection equals the 158 IDs flagged `common_eligible = 1` in S1. On those same frames, count `joint_success = 1` separately for each model. Joint success requires `signed_margin > 0.2`, `reference_error ≤ 0.1`, `structure_error ≤ 1.0` and `background_disturbance ≤ 0.1`. The script checks both recorded success flags against the continuous outcomes on every eligible S2 row.

| Model in S2 | Joint successes on that model's eligible frames | Joint successes on the 158 common frames | Abstract rate |
| --- | ---: | ---: | ---: |
| `monodepth2` (Monodepth2 R18) | 106/176 (60.23%) | 95/158 (60.13%) | 60.1% |
| `midas` (MiDaS DPT-Hybrid) | 134/200 (67.00%) | 101/158 (63.92%) | 63.9% |
| `dav2` (Depth Anything V2 Small) | 147/177 (83.05%) | 129/158 (81.65%) | 81.6% |

Each percentage is rounded directly from the count divided by its denominator. For example, 129/158 is 81.64557% before rounding.

## Output guide

| Paper item | Script output | Calculation or source |
| --- | --- | --- |
| Table 1 | `Table 1` in the terminal | Full-run margin and joint successes over each model's eligible frames, plus joint successes on the common set. |
| Figure 1 | `outputs/fig_a_margin_joint_asr.*` | Both Table 1 model-specific rates, with image-level 95% percentile intervals. Each interval uses 5,000 bootstrap samples of eligible rows with replacement and seed 0. |
| Table 2 | `Table 2` in the terminal | Two adapted baselines and full CORA on the 200-frame cohort. Rates and median errors use eligible rows within each run. |
| Table 3 and Supplementary Figure S1 | `Table 3` and `outputs/fig_b_attack_stages.*` | Diagnostic-subset margin and joint rates for random, pair-only and full. Each random rate is the arithmetic mean of the rates for seeds 0, 1 and 2. |
| Table 4 and Supplementary Figure S2 | `Table 4` and `outputs/fig_c_ablation_ratios.*` | Diagnostic-subset success rates and median errors. The figure follows the original plotting convention of dividing each four-decimal table median by the corresponding full-protocol median. |
| Table 5 | `Table 5` in the terminal | Full-run joint successes at structure-error cutoffs of 0.8, 1.0 and 1.2 with the other pass criteria fixed. |
| Supplementary Table S1 | `Table S1` in the terminal | Within-sequence counts and joint rates after omitting each sequence. The omitted-sequence rate pools the remaining eligible frames. `--` denotes zero eligible frames. |
| Figure 2 | Qualitative examples, supplied in the submitted manuscript | Recreating the panels requires the selected KITTI-MOTS RGB frames and instance masks, patched RGB images, and corresponding clean and patched depth predictions. The CSVs contain frame identifiers and scalar measurements only. |

`analyze_cora.py` adapts the original analysis code's full-run selection and eligible-frame counting to the submitted CSVs. `generate_paper_figures_cora.py` retains the original plotting layouts and derives their inputs from the CSVs, including the bootstrap intervals.
