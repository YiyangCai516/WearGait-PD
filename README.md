# Temporal leakage in wearable jerk prediction

Maintained by [Yiyang](https://github.com/YiyangCai516).

How early can a wearable detect a change in gait? In WearGait-PD, a centred filter used acceleration recorded up to 10 ms after the jerk mark when classifying the window immediately before it. We compared filters on the same windows, then tested how often a model using only past measurements could anticipate a jerk mark or a video-annotated stagger onset.

The second test makes a decision every half second. The two analyses use different sampling schemes, models and metrics, so a classification score on selected windows tells us little about how many events the device would catch in regular use.

## Recreate the two figures and tables

To reproduce Figures 1 and 2 and both tables, run the commands below from this directory in a fresh Python 3.13 environment. The three CSVs in [results](results) contain all the aggregate values you need. You can skip the Synapse download for this step.

```sh
python -m pip install -r requirements.txt
python -B smoke.py
python -B causal_figures.py
```

The smoke test uses synthetic signals to check whether future samples affect earlier features, which events fall inside a target bin and how the threshold handles tied scores. The plotting script writes vector PDFs, 600 dpi PNGs and two editable CSV tables to `analysis/`.

| Input | Contents | Output |
|---|---|---|
| matched.csv | Seven matched conditions and paired participant bootstrap intervals | Figure 1 |
| regular.csv | Lower-back forecasts, geographic transfer and aligned sensor comparisons | Figure 2 and Tables 1–2 |
| strata.csv | Eight task-specific false-positive rates for stagger onset | Figure 2E |

### Reading the figures

Figure 1B shows the mean and standard deviation of macro F1 across five participant folds. For Figure 1C, we pooled the predictions across folds before calculating each score. We then subtracted each model's score from the centred model's score at zero gap. Subtracting the fold means in panel B can give a slightly different result.

In Figure 2, the gap runs from the exclusive end of the one-second input window to the start of a half-second target bin. An event can occur anywhere in that bin, so a 50 ms gap alone cannot establish how much warning a person would receive. Each false alarm counts as one decision, and we report the rate per minute of observation. Average precision (AP) appears as a percentage in the figure and a proportion in the tables.

## Full analysis with authorised access

Request [WearGait-PD V1](https://www.synapse.org/Synapse:syn55052683) through Synapse and follow its access conditions. Check the release against the [dataset DOI](https://doi.org/10.7303/syn52540892) and [study description](https://doi.org/10.1038/s41597-026-06806-2). Matching file counts alone cannot verify the release.

Keep the original filenames. The preparation script sorts them to assign local record keys.

| Synapse folder | Standard task CSVs | Local directory |
|---|---:|---|
| syn61370558 | 793 | `data/PD/` |
| syn61370552 | 680 | `data/Control/` |

Start with a fresh working copy. These scripts read tens of gigabytes and cache intermediate results. Run one command at a time in the order below, with Python assertions enabled. Keep raw records, intermediate files and individual predictions private. This repository excludes those files and the participant manifest.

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

The first two scripts cache the signals and compute reference predictions. The next two calculate features from trailing windows and construct the regular decision bins. We fit the models, select thresholds and test performance on separate groups of participants. The final checks cover window alignment, transfer between regions and paired AP differences.

With `--recomputed`, the plotting script reads your tables from `analysis/tables/`. Compare them with the corresponding rows in `results/`, which covers only the figures and tables in the manuscript.

### Checks against the study results

We had usable lower-back signals for 184 participants and chest signals for all 185. The matched analysis included 19,450 windows. At a 50 ms gap, the lower-back models made 154,624 regular decisions per outcome. Across the held-out folds, they detected 520 of 6,909 jerk-positive intervals and 17 of 446 intervals containing a stagger onset.

## Reproducibility and disclosure

We tested the packaged code with synthetic signals and regenerated both figures and tables from the study's aggregate results. An independent rerun of the full cohort remains outstanding. OpenAI Codex assisted with writing and checking the analysis code, verifying numerical results and plotting the data. The plotting script draws the timing diagram from the filter definitions.

Please cite WearGait-PD and identify the Git commit you used. The original dataset remains subject to its own terms. This repository grants no rights to redistribute it.
