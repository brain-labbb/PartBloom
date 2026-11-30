"""External resources: vendored TRELLIS / DINOv2 code and pretrained weights."""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PIPELINE = PACKAGE / "pipeline"
PROJECT = PACKAGE.parent
VENDOR = Path(os.environ.get("PARTBLOOM_VENDOR", str(PROJECT / "vendor"))).resolve()
WEIGHTS_ROOT = Path(os.environ.get("PARTBLOOM_WEIGHTS", str(PROJECT / "weights"))).resolve()


def support_path(folder):
    """Refined support coordinates in SLat order."""
    return Path(folder) / 'support.npy'
