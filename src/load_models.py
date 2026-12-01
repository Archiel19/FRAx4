import os
import sys
from types import SimpleNamespace

import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

# The bundled CycleGAN fork uses its original top-level-package import layout.
# Add its package directory explicitly so it works through the editable install
# as well as when the repository is used outside the submodule directory.
_CYCLEGAN_PACKAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "pytorch-CycleGAN-and-pix2pix",
    "cyclegan_and_pix2pix",
)
if _CYCLEGAN_PACKAGE_DIR not in sys.path:
    sys.path.insert(0, _CYCLEGAN_PACKAGE_DIR)

from models.test_model import TestModel


def build_unet(args: dict) -> ResidualEncoderUNet:
    """Builds a ResidualEncoderUnet from the official nnUNet repository.

    The code was extended to implement a padding_mode option.

    U-Net configuration taken from nnunetv2/experiment_planning/experiment_planners/
    residual_unets/residual_encoder_unet_planners.py.
    """

    UNet_blocks_per_stage_encoder = (1, 3, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6)
    UNet_blocks_per_stage_decoder = (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    UNet_base_num_features = 32
    max_num_features = 512
    norm_types = {"batch": torch.nn.BatchNorm2d, "instance": torch.nn.InstanceNorm2d}

    def _features_per_stage(num_stages):
        return tuple(
            [min(max_num_features, UNet_base_num_features * 2**i) for i in range(num_stages)]
        )

    unet = ResidualEncoderUNet(
        input_channels=3,
        n_stages=args.unet_num_stages,
        features_per_stage=_features_per_stage(args.unet_num_stages),
        n_blocks_per_stage=UNet_blocks_per_stage_encoder[: args.unet_num_stages],
        n_conv_per_stage_decoder=UNet_blocks_per_stage_decoder[: args.unet_num_stages - 1],
        kernel_sizes=args.unet_kernel_sizes,
        strides=args.unet_strides,
        num_classes=len(args.class_names),
        conv_op=torch.nn.Conv2d,
        conv_bias=True,
        padding_mode=args.unet_padding_mode,
        norm_op=norm_types[args.unet_norm],
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=True,
    )
    return unet


def load_generator(args: dict, HtoM: bool = True) -> TestModel:
    """Builds and loads a CycleGAN generator for testing, in eval mode.

    Model definition taken from the official CycleGAN repository.

    Args:
        HtoM (bool, optional): whether to load the historical-to-modern generator.
            If False, loads the modern-to-historical generator. Defaults to True.
    """

    split_path = os.path.normpath(args.gan_checkpoint_dir).split(os.sep)
    opt = SimpleNamespace(
        verbose=False,
        # Unused but necessary options
        preprocess="crop_and_resize",
        init_type="normal",
        init_gain=0.02,
        # Architecture
        input_nc=3,
        output_nc=3,
        ngf=64,
        netG="resnet_9blocks",
        norm="instance",
        no_dropout=True,
        gpu_ids=[],
        # Checkpoint
        isTrain=False,
        load_iter=0,
        epoch=args.gan_checkpoint_name,
        checkpoints_dir=os.path.join(os.sep, *split_path[:-1]),
        name=split_path[-1],
        model_suffix="_A" if HtoM else "_B",
    )

    cyclegan = TestModel(opt)
    cyclegan.setup(opt)

    generator = cyclegan.netG
    generator.eval()
    return generator
