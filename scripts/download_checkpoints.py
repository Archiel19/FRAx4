from huggingface_hub import snapshot_download
import os

repo_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

snapshot_download(
    repo_id="martalorau/FRAx4",
    repo_type="dataset",
    allow_patterns="FRAx4_checkpoints/**",
    local_dir=repo_dir
)
