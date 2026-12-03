#!/bin/bash

readonly SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/constants.sh"

dataset_dir="${1:-$DATA_DIR}"
if [[ ! -d "$dataset_dir" ]]; then
    echo "Error: '$dataset_dir' is not a valid directory."
    echo "Usage: $0 [<dataset_dir> (default: $DATA_DIR)]"
    exit 1
fi
dataset_dir="$(cd -- "$dataset_dir" && pwd -P)"

dataset_name="FRAx4" # Modify if using a custom dataset
styles=("Cassini" "Etat-Major" "SCAN50")  # Modify if using a custom dataset
sources=("historical" "modern")
targets=("trainA" "trainB")

for style in ${styles[@]}; do
    parent_dir="${GAN_DIR}/datasets/${dataset_name}/${style}"
    mkdir -p "${parent_dir}"
    for ((i=0; i < 2; i++)); do
        target="${parent_dir}/${targets[$i]}"
        source="${dataset_dir}/${style}/${sources[$i]}/raster"
        rm -rf -- "$target"
        echo "Linking from ${source} to ${target}..."
        ln -sf -- "$source" "$target"
    done
done
