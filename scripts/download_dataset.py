from huggingface_hub import hf_hub_download
import tarfile
import os

repo_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

archive_path = hf_hub_download(
    repo_id="martalorau/FRAx4",
    repo_type="dataset",
    filename="FRAx4.tar.gz",
    local_dir=repo_dir
)

with tarfile.open(archive_path, "r:gz") as tar:
    tar.extractall(path=os.path.join(repo_dir, "FRAx4"))
