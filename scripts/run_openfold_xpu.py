#!/usr/bin/env python3
"""
OpenFold inference on Intel XPU (Ponte Vecchio / PVC)
ALCF Aurora and Sunspot systems

Usage:
    python scripts/run_openfold_xpu.py --fasta_path input.fasta --output_dir out/

Tested on:
    - Sunspot (128-node Intel PVC testbed, ALCF)
    - torch 2.10.0a0+git449b176 (XPU build)
    - intel_extension_for_pytorch 2.10.10+gitd0f992f
"""

import sys
import argparse
import math
import pathlib
import warnings

warnings.filterwarnings('ignore')

# Must be called before any openfold import
from openfold.utils.xpu_compat import enable_xpu_compat, get_xpu_device, redirect_cuda_to_xpu
enable_xpu_compat()

import torch
import intel_extension_for_pytorch as ipex

from openfold.config import model_config
from openfold.model.model import AlphaFold
from openfold.data import data_transforms


def parse_args():
    p = argparse.ArgumentParser(description='Run OpenFold inference on Intel XPU')
    p.add_argument('--fasta_path', required=True, help='Input FASTA file')
    p.add_argument('--output_dir', required=True, help='Output directory')
    p.add_argument('--model_device', default=None, help='Device (default: xpu:0 or cpu)')
    p.add_argument('--config_preset', default='model_1', help='Model config preset')
    p.add_argument('--num_recycles', type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.model_device) if args.model_device else get_xpu_device()
    redirect_cuda_to_xpu()

    print(f'Device: {device}')
    if device.type == 'xpu':
        print(f'XPU tiles: {torch.xpu.device_count()}')
        print(f'XPU device: {torch.xpu.get_device_name(0)}')

    # Load model
    cfg = model_config(args.config_preset, train=False, low_prec=True)
    model = AlphaFold(cfg).to(device).eval()
    print(f'AlphaFold model loaded on {device}')

    # TODO: Add FASTA parsing, featurization, and inference
    # See openfold/run_pretrained_openfold.py for the full pipeline
    print('Note: Full pipeline (MSA search + inference) requires database setup.')
    print('For XPU-specific changes, see openfold/utils/xpu_compat.py')


if __name__ == '__main__':
    main()
