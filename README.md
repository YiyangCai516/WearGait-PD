# WearGait-PD | Temporal leakage and wearable jerk prediction

**Code maintainer**  [Yiyang](https://github.com/YiyangCai516)

This analysis asks how much of a classifier’s apparent performance survives when each decision can use only past acceleration. It compares matched windows with regular forecasts of jerk marks and video-annotated stagger onsets. The two tasks use different sampling schemes, models and metrics.

## Recreate the two figures and tables

Run these commands in this folder in a fresh Python 3.13 environment. The plotting step reads only the three aggregate CSVs in [results](results). It needs no Synapse account or participant files.

```sh
python -m pip install -r requirements.txt
python -B smoke.py
python -B causal_figures.py
```

Outputs in `analysis/` include vector PDFs, 600 dpi PNGs and two editable CSV tables. The synthetic smoke test checks whether changing future observations affects causal features, verifies target bin boundaries and checks threshold selection under tied scores.

| Input | Contents | Output |
|---|---|---|
| matched.csv | Seven matched conditions and paired participant bootstrap intervals | Figure 1 |
| regular.csv | Lower-back forecasts, geographic transfer and aligned sensor comparisons | Figure 2 and Tables 1–2 |
| strata.csv | Eight task-specific false-positive rates for stagger onset | Figure 2E |

In Figure 1, the mean and SD refer to five participant folds. The loss is the pooled macro F1 of the centred zero-gap classifier minus that of each comparator. The two summaries need not be identical after subtraction. In Figure 2, the gap is measured from the exclusive end of a one-second input to the start of a 0.5-second outcome bin. A nominal 50 ms gap is not a clinical warning time. False positives count individual decisions per evaluated minute. AP denotes average precision. The plots use percentages, while the AP columns in the tables use proportions.

## Full analysis with authorised access

Obtain [WearGait-PD V1](https://www.synapse.org/Synapse:syn55052683) under its own access conditions. See the [dataset DOI](https://doi.org/10.7303/syn52540892) and the [data descriptor](https://doi.org/10.1038/s41597-026-06806-2). Use standard task CSVs with their original filenames. Place 793 files from syn61370558 in `data/PD/` and 680 from syn61370552 in `data/Control/`. No raw data, individual predictions or participant manifest is distributed here. The script assigns local record keys from sorted filenames. Check the dataset release independently. Counts alone do not establish that the files are identical.

Use a fresh working copy and a single process at a time. The following optional steps read tens of gigabytes and create local caches. Keep assertions enabled and keep data, intermediates and participant-level outputs private. Run in the order shown.

```sh
python -B prepare.py
python -B evaluate.py
python -B causal_signals.py
python -B causal_windows.py
python -B causal_predict.py
python -B causal_thigh.py
python -B causal_audit.py
python -B causal_ap.py
python -B causal_figures.py --recomputed
```

The first two scripts prepare sensor caches and reference predictions. The next two build trailing features and regular decision bins. The prediction scripts fit the models, calibrate on separate participants and evaluate on held-out participants. The final checks test alignment and transfer and estimate paired AP differences. The flag `--recomputed` switches the figure inputs to `analysis/tables/`. Compare the re-created tables with the corresponding rows in `results/`. The aggregate files cover only the reported figures and tables.

Expected counts include 184 participants with usable lower-back signals, 185 with chest signals, 19,450 matched windows and 154,624 lower-back decisions at 50 ms. At that gap, the grouped lower-back models detected 520 of 6,909 jerk-positive bins and 17 of 446 stagger-positive bins.

## Reproducibility and disclosure

The results come from the study analysis. The packaged scripts were checked with synthetic inputs and by regenerating the displays from aggregate results. This release has not undergone an independent full-cohort replication. OpenAI Codex assisted with analysis code, checks, numerical verification and plotting. Figures are generated from the stated timing rules and numerical summaries.

This repository does not redistribute or license the source dataset. Please cite the original WearGait-PD dataset and use the specific Git commit when referring to these scripts.
