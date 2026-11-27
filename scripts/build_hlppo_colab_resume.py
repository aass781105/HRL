"""Build the resumable 6-to-10 Colab package from the tested Colab bundle."""

from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "HLPPO_8to12_State44_Colab.zip"
OUTPUT = ROOT / "outputs" / "HLPPO_6to10_State44_g1_l098_Colab_Resume.zip"
PREFIX = "hlppo_colab_6to10_resume/"
UPDATED = (
    "train_hl_ppo_gate.py", "params.py", "model/hl_logical_env.py",
    "model/hl_checkpointing.py", "model/hl_training_resume.py",
)


def main():
    source_config = ROOT / "yaml_config" / "HLPPO_DueChange_6to10.yml"
    config = yaml.safe_load(source_config.read_text(encoding="utf-8-sig"))
    name = "HLPPO_DueChange_6to10_State44_g1_l098_colab"
    config.update(
        hl_ppo_gamma=1.0, hl_ppo_gae_lambda=0.98,
        hl_ppo_name=name, hl_ppo_checkpoint_every=10,
        ll_ppo_model_path="trained_weights/lower_level/referencePPO.pth",
        hl_ppo_model_path=f"trained_weights/high_level/{name}_best_val.pth",
    )
    smoke = dict(config, hl_ppo_name=name + "_smoke", hl_ppo_updates=4,
                 hl_ppo_num_envs=3, hl_ppo_max_parallel_envs=2,
                 init_jobs=8, event_horizon=8,
                 hl_due_date_change_count=2, hl_due_date_advance_count=1,
                 hl_due_date_delay_count=1, hl_ppo_instance_episodes=2,
                 hl_ppo_validate_every=2, hl_ppo_validation_seeds=[999],
                 hl_ppo_minibatch_size=32, hl_ppo_update_epochs=1,
                 hl_ppo_checkpoint_every=1)
    temporary = OUTPUT.with_suffix(".zip.tmp")
    with ZipFile(SOURCE) as source, ZipFile(temporary, "w", ZIP_DEFLATED) as output:
        for info in source.infolist():
            if not info.filename.startswith("hlppo_colab/") or info.is_dir():
                continue
            relative = str(PurePosixPath(info.filename).relative_to("hlppo_colab"))
            if relative in UPDATED or relative == "README.md" or relative.startswith("yaml_config/"):
                continue
            output.writestr(PREFIX + relative, source.read(info))
        for relative in UPDATED:
            output.write(ROOT / relative, PREFIX + relative)
        output.write(ROOT / "scripts" / "HLPPO_Colab_Resume_README.md", PREFIX + "README.md")
        output.writestr(PREFIX + "yaml_config/full300.yml", yaml.safe_dump(config, sort_keys=False))
        output.writestr(PREFIX + "yaml_config/smoke_resume.yml", yaml.safe_dump(smoke, sort_keys=False))
    with ZipFile(temporary) as output:
        if output.testzip() is not None:
            raise RuntimeError("Generated ZIP failed CRC verification")
    temporary.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
