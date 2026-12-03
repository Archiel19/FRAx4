readonly PYTHON=python3 # python
readonly REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

readonly SRC_DIR="${REPO_DIR}/src"
readonly DATA_DIR="${REPO_DIR}/FRAx4"
readonly GAN_DIR="${REPO_DIR}/pytorch-CycleGAN-and-pix2pix/cyclegan_and_pix2pix"
readonly GAN_DATA_DIR="${GAN_DIR}/datasets/FRAx4"

readonly OUTPUT_DIR_TRAIN="${REPO_DIR}/train_logs"
readonly UNET_CHECKPOINTS_TRAIN="${REPO_DIR}/checkpoints/unet"
readonly GAN_CHECKPOINTS_TRAIN="${REPO_DIR}/checkpoints/cyclegan"

readonly OUTPUT_DIR_TEST="${REPO_DIR}/test_logs"
readonly UNET_CHECKPOINTS_TEST="${REPO_DIR}/FRAx4_checkpoints/unet"
readonly GAN_CHECKPOINTS_TEST="${REPO_DIR}/FRAx4_checkpoints/cyclegan"
