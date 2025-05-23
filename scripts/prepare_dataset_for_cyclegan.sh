#!/bin/bash

readonly SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/constants.sh"

frax4_dir="${1:-$DATA_DIR}"
if [[ ! -d "$frax4_dir" ]]; then
    echo "Error: '$frax4_dir' is not a valid directory."
    echo "Usage: $0 [<frax4_dir> (default: $DATA_DIR)]"
    exit 1
fi

styles=("Cassini" "Etat-Major" "SCAN50")
sources=("historical" "modern")
targets=("trainA" "trainB")

for style in ${styles[@]}; do
    parent_dir="${GAN_DIR}/datasets/FRAx4/${style}"
    mkdir -p "${parent_dir}"
    for ((i=0; i < 2; i++)); do
        target="${parent_dir}/${targets[$i]}"
        source="${frax4_dir}/${style}/${sources[$i]}/raster"
        rm -rf ${target}
        echo "Linking from ${source} to ${target}..."
        ln -sf ${source} ${target}
    done
done
