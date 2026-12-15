"""Write MicroSplit configs and run the standalone scripts in the separate MicroSplit conda environment."""

import pandas as pd
from pathlib import Path
from typing import List, Optional
import subprocess
import yaml


def create_combine_config(
    sample_id: str,
    input_dir: Path,
    output_dir: Path,
    channels: List[str] = ["DNA", "RNA", "ER", "AGP", "Mito"],
    normalize: bool = True,
) -> Path:
    """Write `configs/<sample_id>_combine.yaml` for channel combination and return its path."""
    config = {
        "sample_id": sample_id,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "channels": channels,
        "normalize": normalize,
    }

    config_dir = Path("configs")
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / f"{sample_id}_combine.yaml"

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return config_path


def create_predict_config(
    sample_id: str,
    input_dir: Path,
    output_dir: Path,
    model_checkpoint: Path,
    target_channels: List[str] = ["DNA", "RNA", "ER", "AGP", "Mito"],
    num_samples: int = 10,
) -> Path:
    """Write `configs/<sample_id>_predict.yaml` for MicroSplit prediction and return its path."""
    config = {
        "sample_id": sample_id,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "model_checkpoint": str(model_checkpoint),
        "target_channels": target_channels,
        "num_samples": num_samples,
    }

    config_dir = Path("configs")
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / f"{sample_id}_predict.yaml"

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return config_path


def run_combine(
    config_path: Path, env_name: str = "microsplit", verbose: bool = True
) -> bool:
    """Run `scripts/run_microsplit_combine.py` in conda env `env_name`; True on success."""
    cmd = [
        "conda",
        "run",
        "-n",
        env_name,
        "--no-capture-output",
        "python",
        "scripts/run_microsplit_combine.py",
        "--config",
        str(config_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if verbose:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(f"STDERR: {result.stderr}")

    return result.returncode == 0


def run_predict(
    config_path: Path, env_name: str = "microsplit", verbose: bool = True
) -> bool:
    """Run `scripts/run_microsplit_predict.py` in conda env `env_name`; True on success."""
    cmd = [
        "conda",
        "run",
        "-n",
        env_name,
        "--no-capture-output",
        "python",
        "scripts/run_microsplit_predict.py",
        "--config",
        str(config_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if verbose:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(f"STDERR: {result.stderr}")

    return result.returncode == 0


def batch_process_samples(
    samples_df: pd.DataFrame,
    input_dir: Path,
    output_dir: Path,
    model_checkpoint: Optional[Path] = None,
    channels: List[str] = ["DNA", "RNA", "ER", "AGP", "Mito"],
    combine_only: bool = False,
    env_name: str = "microsplit",
) -> pd.DataFrame:
    """Combine (and, with a checkpoint and not `combine_only`, predict) each `Sample_ID`; returns a status table."""
    results = []

    for _, row in samples_df.iterrows():
        sample_id = row["Sample_ID"]

        combine_config = create_combine_config(
            sample_id=sample_id,
            input_dir=input_dir,
            output_dir=output_dir / "combined",
            channels=channels,
        )

        combine_success = run_combine(combine_config, env_name=env_name)

        predict_success = None
        if not combine_only and model_checkpoint is not None:
            predict_config = create_predict_config(
                sample_id=sample_id,
                input_dir=output_dir / "combined",
                output_dir=output_dir / "predicted",
                model_checkpoint=model_checkpoint,
                target_channels=channels,
            )

            predict_success = run_predict(predict_config, env_name=env_name)

        results.append(
            {
                "Sample_ID": sample_id,
                "combine_success": combine_success,
                "predict_success": predict_success,
            }
        )

    return pd.DataFrame(results)
