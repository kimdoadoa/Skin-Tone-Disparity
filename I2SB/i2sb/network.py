# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os
import pickle
import torch

from guided_diffusion.script_util import create_model

from . import util
from .ckpt_util import (
    I2SB_IMG256_UNCOND_PKL,
    I2SB_IMG256_UNCOND_CKPT,
    I2SB_IMG256_COND_PKL,
    I2SB_IMG256_COND_CKPT,
    I2SB_IMG512_UNCOND_PKL,
    I2SB_IMG512_UNCOND_CKPT,
    I2SB_IMG512_COND_PKL,
    I2SB_IMG512_COND_CKPT,
)

from ipdb import set_trace as debug

class Image256Net(torch.nn.Module):
    def __init__(self, log, noise_levels, use_fp16=False, cond=False, run_patch=False, pretrained_adm=False, ckpt_dir="data/"):
        super(Image256Net, self).__init__()

        # initialize model
        ckpt_pkl = os.path.join(ckpt_dir, I2SB_IMG256_COND_PKL if cond else I2SB_IMG256_UNCOND_PKL)
        with open(ckpt_pkl, "rb") as f:
            kwargs = pickle.load(f)
        kwargs["use_fp16"] = use_fp16
        if cond:
            in_channels = 6        #이전 코드 in_channels * 2
            # print(f"if cond is true : in_channels {in_channels}")
        if run_patch:
            in_channels = 8  #이전 코드 in_channels + 2
        kwargs["in_channels"] = in_channels
        self.diffusion_model = create_model(**kwargs)
        log.info(f"[Net] Initialized network from {ckpt_pkl}! Size={util.count_parameters(self.diffusion_model)}!")

        # load (modified) adm ckpt
        if pretrained_adm:
            ckpt_pt = os.path.join(ckpt_dir, I2SB_IMG256_COND_CKPT if cond else I2SB_IMG256_UNCOND_CKPT)
            out = torch.load(ckpt_pt, map_location="cpu")
            self.diffusion_model.load_state_dict(out)
            log.info(f"[Net] Loaded pretrained adm {ckpt_pt}!")

        self.diffusion_model.eval()
        self.cond = cond
        self.run_patch = run_patch
        self.noise_levels = noise_levels

    def forward(self, x, steps, cond=None, x_pos=None):

        t = self.noise_levels[steps].detach()
        assert t.dim()==1 and t.shape[0] == x.shape[0]

        x = torch.cat([x, cond], dim=1) if self.cond else x
        x = torch.cat([x, x_pos], dim=1) if self.run_patch else x
        return self.diffusion_model(x, t)


# def load_partial_state_dict(model, loaded_state_dict, logger=None):
#     model_state = model.state_dict()
#     filtered_dict = {}

#     for k, v in loaded_state_dict.items():
#         if k not in model_state:
#             if logger:
#                 logger.warning(f"⚠️ Unexpected key: {k}")
#             continue
#         if model_state[k].shape != v.shape:
#             if logger:
#                 logger.warning(f"❌ Shape mismatch: {k}: ckpt {v.shape} vs model {model_state[k].shape}")
#             continue
#         filtered_dict[k] = v

#     missing, unexpected = model.load_state_dict(filtered_dict, strict=False)

#     if logger:
#         logger.info(f"✅ Loaded {len(filtered_dict)} matched weights.")
#         logger.info(f"   ➕ Missing: {len(missing)}, ❗ Unexpected: {len(unexpected)}")
#     else:
#         print(f"✅ Loaded {len(filtered_dict)} weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")


class Image512Net(torch.nn.Module):
    def __init__(self, log, noise_levels, use_fp16=False, cond=False, run_patch=False, pretrained_adm=False, ckpt_dir="data/"):
        super(Image512Net, self).__init__()

        # initialize model
        ckpt_pkl = os.path.join(ckpt_dir, I2SB_IMG512_COND_PKL if cond else I2SB_IMG512_UNCOND_PKL)
        with open(ckpt_pkl, "rb") as f:
            kwargs = pickle.load(f)
        kwargs["use_fp16"] = use_fp16
        if cond:
            in_channels = 6        #이전 코드 in_channels * 2
            # print(f"if cond is true : in_channels {in_channels}")
        if run_patch:
            in_channels = 8  #이전 코드 in_channels + 2
            # print(f"if run_patch is true : in_channels {in_channels}")
        kwargs["in_channels"] = in_channels
        # kwargs["channel_mult"] = "1,1,2,2,4,4"
        print(f"kwargs before model creation: {kwargs}")

        self.diffusion_model = create_model(**kwargs)
        log.info(f"[Net] Initialized network from {ckpt_pkl}! Size={util.count_parameters(self.diffusion_model)}!")

        # load (modified) adm ckpt
        if pretrained_adm:
            print("pretrained_adm is true")
            ckpt_pt = os.path.join(ckpt_dir, I2SB_IMG512_COND_CKPT if cond else I2SB_IMG512_UNCOND_CKPT)
            out = torch.load(ckpt_pt, map_location="cpu")
            # state_dict = out["diffusion_model"] if "diffusion_model" in out else out
            # load_partial_state_dict(self.diffusion_model, state_dict, log)
            self.diffusion_model.load_state_dict(out)
            log.info(f"[Net] Loaded pretrained adm {ckpt_pt}!")

        self.diffusion_model.eval()
        self.cond = cond
        self.run_patch = run_patch
        self.noise_levels = noise_levels

    def forward(self, x, steps, cond=None, x_pos=None):

        t = self.noise_levels[steps].detach()
        assert t.dim()==1 and t.shape[0] == x.shape[0]
        # print(f"t.shape : {t.shape}") -> torch.Size([2])
        # print(f"x shape before concat : {x.shape}") -> torch.Size([2, 3, 512, 512])
        x = torch.cat([x, cond], dim=1) if self.cond else x
        x = torch.cat([x, x_pos], dim=1) if self.run_patch else x
        # print(f"x shape after concat with cond: {x.shape}") -> torch.Size([2, 6, 512, 512])

        return self.diffusion_model(x, t)
    