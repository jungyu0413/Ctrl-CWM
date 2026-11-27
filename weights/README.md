# Weights

`scripts/train_prediction.py` writes the stage-1 world model to `weights/<dataset>_prediction.pth` and
`scripts/train_generation.py` writes the actor and critic to `weights/<dataset>_ctrlcwm.pth` (`--out`, default
`weights`). `scripts/generate.py` and `scripts/evaluate_prediction.py` take the checkpoint with `--checkpoint`.
Pretrained weights will be released on the [release page](https://github.com/jungyu0413/Ctrl-CWM/releases); place
them here under the same names.
