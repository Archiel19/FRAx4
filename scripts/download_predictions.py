import argparse
import os

from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--cassini", action="store_true")
parser.add_argument("--etat_major", action="store_true")
parser.add_argument("--scan50", action="store_true")
args = parser.parse_args()

repo_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
collections = {
    "cassini": "Cassini.tar.gz",
    "etat_major": "Etat-Major.tar.gz",
    "scan50": "SCAN50.tar.gz",
}
selected = [filename for name, filename in collections.items() if getattr(args, name)]

snapshot_download(
    repo_id="martalorau/FRAx4",
    repo_type="dataset",
    allow_patterns=[f"FRAx4_predictions/{filename}" for filename in selected]
    if selected else "FRAx4_predictions/**",
    local_dir=repo_dir
)
