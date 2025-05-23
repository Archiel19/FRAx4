#!/bin/bash

readonly SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/constants.sh"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <map style> [<experiment name suffix>]"
    exit 1
fi

style="$1"
suffix="$2"

case "${style}" in
    "Cassini")
        crop_size=1000
        ;;
    "Etat-Major"|"SCAN50")
        crop_size=500
        ;;
    *)
        echo "Error: Invalid map style '${style}'. Must be one of: Cassini, Etat-Major, SCAN50."
        exit 1
        ;;
esac

name="${style}_${suffix}"
[[ -z $suffix ]] && name=$style

$PYTHON "${GAN_DIR}/train.py" \
        --dataset_mode frax4 \
        --dataroot "${GAN_DIR}/datasets/FRAx4/${style}/" \
        --checkpoints_dir $GAN_CHECKPOINTS_TRAIN \
        --name $name \
        --preprocess crop_and_resize \
        --crop_size $crop_size \
        --load_size 256 \
        --lambda_identity 0.5 \
        --lambda_translation 0.5 \
        --lambda_cycle 1.0 \
        --lambda_gan 1.0 \
        --n_epochs 100 \
        --n_epochs_decay 0 \
        --pool_size 0 \
        --save_by_iter \
        --no_html \
        --display_id -1 \
        --gpu_ids 0

# Ablations:
# - Translation loss: --lambda_translation 0
# - Data: use Cassini colored labels as trainB for all styles