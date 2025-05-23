#!/bin/bash

readonly SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/constants.sh"

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <map style> <baseline> [<fold number>] (required if baseline is A)"
    exit 1
fi

style="$1"
baseline="$2"
fold=""

case "$style" in
    "Cassini")
        crop_size=1000
        ;;
    "Etat-Major"|"SCAN50")
        crop_size=500
        ;;
    *)
        echo "Error: Invalid style '$style'. Must be one of: Cassini, Etat-Major, SCAN50."
        exit 1
        ;;
esac

if [ "$baseline" == "A" ]; then
    if [ "$#" -ne 3 ]; then
        echo "Error: When baseline is 'A', you must provide a <fold number> (>= 1)."
        exit 1
    fi

    fold="$3"
    if ! [[ "$fold" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: fold must be an integer >= 1."
        exit 1
    fi
fi

case "$baseline" in
    "A")
        input_subdir="historical/raster"
        labels_subdir="historical/labels"
        split_key="folds"
        fold_number_opt="--fold_number ${fold}"
        output_subdir="A/fold${fold}"
        ;;
    "B")
        input_subdir="historical/raster"
        labels_subdir="modern/labels"
        split_key="default"
        output_subdir="B"
        ;;
    "C")
        input_subdir="modern/raster"
        labels_subdir="modern/labels"
        split_key="default"
        output_subdir="C"
        ;;
    *)
        echo "Error: Invalid baseline '$baseline'. Must be one of: A, B, C."
        exit 1
        ;;
esac

$PYTHON "${SRC_DIR}/segmentation.py" \
        --input_path "${DATA_DIR}/${style}/${input_subdir}" \
        --labels_path "${DATA_DIR}/${style}/${labels_subdir}" \
        --split_config_path "${SRC_DIR}/dataset_splits.json" \
        --split_key $split_key \
        --output_dir "${OUTPUT_DIR_TRAIN}/${style}/${output_subdir}" \
        --unet_checkpoint_dir "${UNET_CHECKPOINTS_TRAIN}/${style}/${output_subdir}" \
        --crop_size $crop_size \
        train --n_epochs 200 $fold_number_opt
