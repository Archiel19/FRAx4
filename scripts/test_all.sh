#!/bin/bash

readonly SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/constants.sh"

# Argument parsing
log_figures=""
log_metrics_per_tile=""
log_densities=""

for arg in "$@"; do
    case "$arg" in
        --log_figures) log_figures="$arg" ;;
        --log_metrics_per_tile) log_metrics_per_tile="$arg" ;;
        --log_densities) log_densities="$arg" ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: $0 [--log_figures] [--log_metrics_per_tile] [--log_densities]"
            exit 1
            ;;
    esac
done

styles=("Cassini" "Etat-Major" "SCAN50")
density_gan_indices=(2 1 0)
baselines=("A" "B" "C")

# Call main test script
test_segmentation() {
    local style="$1"
    local hist_or_mod="$2"
    local split_key="$3"
    local output_subdir="$4"
    local unet_checkpoint_subdir="$5"
    local gan_checkpoint_dir="$6"
    local test_opt="$7"

    local crop_size=500
    [[ $style == "Cassini" ]] && crop_size=1000

    [[ $log_densities ]] && split_key=""

    $PYTHON "${SRC_DIR}/segmentation.py" \
        --input_path "${DATA_DIR}/${style}/${hist_or_mod}/raster" \
        --labels_path "${DATA_DIR}/${style}/${hist_or_mod}/labels" \
        --modern_path "${DATA_DIR}/${style}/modern/raster" \
        --split_config_path "${SRC_DIR}/dataset_splits.json" \
        --split_key "$split_key" \
        --output_dir "${OUTPUT_DIR_TEST}/${output_subdir}" \
        --unet_checkpoint_dir "${UNET_CHECKPOINTS_TEST}/${unet_checkpoint_subdir}" \
        --gan_checkpoint_dir "$gan_checkpoint_dir" \
        --crop_size $crop_size $log_figures \
        test $test_opt $log_densities $log_metrics_per_tile

    if [[ $log_densities ]]; then
        $PYTHON "${SCRIPT_DIR}/georeference_and_merge.py" \
            --output_dir "${OUTPUT_DIR_TEST}/${output_subdir}" \
            --dataset_dir $DATA_DIR
    fi

    echo ""
}

# Test each trained CycleGAN model (3 repetitions)
run_gan_reps() {
    local style=$1
    local init_rep=0
    local gan_reps=3

    # For density prediction, use only the best model
    if [[ $log_densities ]]; then
        init_rep=${density_gan_indices[$style_i]}
        gan_reps=$((init_rep + 1))
    fi

    for ((i = init_rep; i < gan_reps; i++)); do
        local output_subdir="${style}/C_${i}"
        local unet_checkpoint_subdir="${style}/C"
        local gan_checkpoint_dir="${GAN_CHECKPOINTS_TEST}/${style}_${i}"
        test_segmentation $style "historical" "default" $output_subdir $unet_checkpoint_subdir $gan_checkpoint_dir ""
    done
}

# Test all baselines for all map collections (styles)
for style_i in "${!styles[@]}"; do
    style="${styles[$style_i]}"
    for baseline in ${baselines[@]}; do
        [[ "$style" == "SCAN50" && "$baseline" == "A" ]] && continue
        [[ "$style" == "SCAN50" && -z $log_figures && -z $log_densities ]] && continue
        echo "Baseline ${baseline} - ${style}"
        case "${baseline}" in
            "A")
                split_key="folds"
                test_opt="--cross_val"
                [[ $log_densities ]] && test_opt="--test_with_average"
            ;;
            "B")
                split_key="default"
                test_opt=""
            ;;
            "C")
                run_gan_reps $style
                continue
            ;;
        esac
        output_subdir="${style}/${baseline}"
        unet_checkpoint_subdir=$output_subdir
        test_segmentation $style "historical" $split_key $output_subdir $unet_checkpoint_subdir "" $test_opt
    done

    if [[ ${log_densities} ]]; then
        # Logs ground truth density, not prediction
        echo "Modern ${style} maps"
        output_subdir="Modern/${style}"
        unet_checkpoint_subdir="${style}/C"
        test_segmentation $style "modern" "" $output_subdir $unet_checkpoint_subdir "" ""
    fi
done
