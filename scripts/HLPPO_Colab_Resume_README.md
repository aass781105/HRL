# Resumable HLPPO State44 on Colab

Normal due-date coefficient: 6-10. Gamma: 1.0. GAE lambda: 0.98.
The formal run uses 300 updates, 21 logical environments, 11 parallel workers,
and validation every 20 updates. The lower-level reference policy is bundled.

Upload `HLPPO_6to10_State44_g1_l098_Colab_Resume.zip` to the root of My Drive.
In a Colab GPU runtime, mount Drive in a Python cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then run the following in a new cell (start and resume use the same command):

```bash
%%bash
set -e
drive=/content/drive/MyDrive
test -d "$drive"
unzip -qn "$drive/HLPPO_6to10_State44_g1_l098_Colab_Resume.zip" -d /content
cd /content/hlppo_colab_6to10_resume
python -m pip install -q -r requirements-colab.txt
python -u run_colab.py --config yaml_config/full300.yml --device cuda \
  --hl_ppo_resume_dir "$drive/HLPPO_runs/DueChange_6to10_State44_g1_l098"
```

The first run starts from scratch. After a disconnect, remount Drive and rerun
the same command. The trainer uses the newest readable checkpoint, checks the
configuration, and continues at the next update of the original 300-update
budget. Keep the same config and directory. Do not run two copies with the
same directory at once. If interrupted between saves, up to nine completed
updates and any unfinished update may need to be recomputed. Checkpoint files,
weights, final CSVs, and plots are stored in the selected Drive directory.

For a deliberate pause, add `--hl_ppo_stop_after_update N` (with N ahead of
the current progress); the checkpoint is written after that update even if
it is not a multiple of ten. Remove the flag when resuming. Do not change
`hl_ppo_updates` to indicate the remaining work. Use a new directory for a
separate experiment. `_best_val.pth` and `_last.pth` are inference weights;
the rotating `_resume_1.pth` and `_resume_2.pth` files are for continuation.

For a short smoke test, replace `full300.yml` with `smoke_resume.yml`, use
a different Drive directory, and add `--hl_ppo_stop_after_update 2`. Then
rerun without the stop flag and check that update 3 is the first new update.
