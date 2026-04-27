# Role 4 LightGBM Runner

## Run
```powershell
python .\role4_lightgbm\run_lightgbm_experiments.py
```

## Outputs
All outputs are under:
`role4_lightgbm/results/`

- `lightgbm_results.csv`: final metrics/time table for all 5 datasets
- `best_params/best_params_<dataset>.json`: selected hyperparameters per dataset
- `trial_logs/<dataset>_trial_log.csv`: tuning trial history
- `predictions/pred_<dataset>.csv`: final test predictions
- `lightgbm_report_section.md`: report-ready baseline section
- `run_metadata.json`: runtime and package metadata

## Notes
- Uses fixed splits in `outputs/<dataset>/`.
- Uses `seed=42`.
- Hyperparameter selection uses validation set only.
- Test set is evaluated once after model selection.
