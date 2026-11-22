# Deep-Learning-for-Epilepsy-Detection
How do different neural network architectures and hyperparameter configurations affect pediatric epileptic seizure detection using EEG signals converted into STFT spectrograms?

## APS360 notebooks

- [ANN baseline](notebooks/ANN_Baseline.ipynb) defines the ANN and evaluates the original
  checkpoint with `TRAIN_ANN = False`. The optional reproduction uses separate output files.
- [Primary CNN](notebooks/CNN_Models.ipynb) defines the CNN and implements weighted-sampling
  training. Run all cells in order. With `TRAIN_CNN = False`, the notebook reports from the
  completed sampler checkpoint and history when available. Set it to `True` to train once.

Select the project `.venv` kernel in VS Code. To train from an Ubuntu SSH session, run
this from the project root.

```bash
nohup .venv/bin/python -u scripts/execute_report_notebooks.py cnn --train >> logs/cnn_primary_sampler_noaug_notebook.log 2>&1 < /dev/null &
```

The runner executes the notebook with the project Python and saves
`outputs/notebooks/progress_report/CNN_Models_trained.ipynb`. Omit `--train` for a
report-only CNN execution. Use `ann` for a report-only ANN execution. Report runs
write timestamped figures under `outputs/figures/progress_report/` and summary CSVs
under `data/reports/`. The CNN training log records progress in
`logs/cnn_primary_sampler_noaug_training.log`.

The earlier Python model and training files remain for compatibility with archived
experiments. The supported sampler experiment defines and trains its model in the CNN notebook.


