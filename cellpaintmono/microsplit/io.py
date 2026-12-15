"""Load MicroSplit outputs without importing MicroSplit."""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import tifffile


def load_combined_image(
    sample_id: str, combined_dir: Path
) -> Optional[tifffile.TiffFile]:
    """Combined image `<sample_id>.tif`, or None if missing."""
    img_path = combined_dir / f"{sample_id}.tif"
    if not img_path.exists():
        return None
    return tifffile.imread(img_path)


def load_predicted_channels(
    sample_id: str,
    predicted_dir: Path,
    channels: List[str] = ["DNA", "RNA", "ER", "AGP", "Mito"],
) -> Dict[str, Optional[tifffile.TiffFile]]:
    """Channel name to predicted image (None if missing) for one sample."""
    channel_images = {}

    for channel in channels:
        img_path = predicted_dir / channel / f"{sample_id}.tif"
        if img_path.exists():
            channel_images[channel] = tifffile.imread(img_path)
        else:
            channel_images[channel] = None

    return channel_images


def load_combine_metadata(sample_id: str, metadata_dir: Path) -> Optional[pd.DataFrame]:
    """Metadata `<sample_id>_combine.csv` of the combination step, or None if missing."""
    metadata_path = metadata_dir / f"{sample_id}_combine.csv"
    if not metadata_path.exists():
        return None
    return pd.read_csv(metadata_path)


def verify_outputs(
    sample_ids: List[str],
    output_dir: Path,
    channels: List[str] = ["DNA", "RNA", "ER", "AGP", "Mito"],
    check_predictions: bool = True,
) -> pd.DataFrame:
    """Per sample: whether the combined image, metadata and (optionally) each predicted channel exist."""
    results = []

    for sample_id in sample_ids:
        combined_path = output_dir / "combined" / f"{sample_id}.tif"
        has_combined = combined_path.exists()

        metadata_path = output_dir / "metadata" / f"{sample_id}_combine.csv"
        has_metadata = metadata_path.exists()

        predicted_channels = {}
        if check_predictions:
            for channel in channels:
                pred_path = output_dir / "predicted" / channel / f"{sample_id}.tif"
                predicted_channels[channel] = pred_path.exists()

        results.append(
            {
                "sample_id": sample_id,
                "has_combined": has_combined,
                "has_metadata": has_metadata,
                **{
                    f"has_{ch}_pred": status
                    for ch, status in predicted_channels.items()
                },
            }
        )

    return pd.DataFrame(results)
