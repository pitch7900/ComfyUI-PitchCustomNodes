import torch
import folder_paths
import comfy.model_management as mm
from comfy.utils import load_torch_file
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
import logging
import os

from .mmaudio.model.networks import MMAudio
from .mmaudio.model.sequence_config import (CONFIG_16K, CONFIG_44K)

log = logging.getLogger(__name__)

if not "mmaudio" in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("mmaudio", os.path.join(folder_paths.models_dir, "mmaudio"))

class PitchMMAudioModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mmaudio_model": (folder_paths.get_filename_list("mmaudio"), {"tooltip": "These models are loaded from the 'ComfyUI/models/mmaudio' -folder",}),
            
            "base_precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
            },
        }

    RETURN_TYPES = ("MMAUDIO_MODEL",)
    RETURN_NAMES = ("mmaudio_model", )
    FUNCTION = "loadmodel"
    CATEGORY = "Pitch/Audio"

    def loadmodel(self, mmaudio_model, base_precision):
       

        device = mm.get_torch_device()
        offload_device = mm.unet_offload_device()
       
        mm.soft_empty_cache()

        base_dtype = {"fp8_e4m3fn": torch.float8_e4m3fn, "fp8_e4m3fn_fast": torch.float8_e4m3fn, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[base_precision]

        mmaudio_model_path = folder_paths.get_full_path_or_raise("mmaudio", mmaudio_model)
        mmaudio_sd = load_torch_file(mmaudio_model_path, device=offload_device)

        with init_empty_weights():
            # small
            if mmaudio_sd["audio_input_proj.0.bias"].shape[0] == 448:
                num_heads = 7
                model = MMAudio(
                        latent_dim=40,
                        clip_dim=1024,
                        sync_dim=768,
                        text_dim=1024,
                        hidden_dim=64 * num_heads,
                        depth=12,
                        fused_depth=8,
                        num_heads=num_heads,
                        latent_seq_len=345,
                        clip_seq_len=64,
                        sync_seq_len=192
                        )
            # large
            elif mmaudio_sd["audio_input_proj.0.bias"].shape[0] == 896:
                num_heads = 14
                model = MMAudio(latent_dim=40,
                        clip_dim=1024,
                        sync_dim=768,
                        text_dim=1024,
                        hidden_dim=64 * num_heads,
                        depth=21,
                        fused_depth=14,
                        num_heads=num_heads,
                        latent_seq_len=345,
                        clip_seq_len=64,
                        sync_seq_len=192,
                        v2=mmaudio_sd["t_embed.mlp.0.weight"].shape[1] == 896
                        )
        model = model.eval()
        for name, param in model.named_parameters():
            # Set tensor to device
            set_module_tensor_to_device(model, name, device=offload_device, dtype=base_dtype, value=mmaudio_sd[name])
        del mmaudio_sd
        log.info(f'Loaded MMAudio model weights from {mmaudio_model_path}')
        if "44" in mmaudio_model:
            model.seq_cfg = CONFIG_44K
        elif "16" in mmaudio_model:
            model.seq_cfg = CONFIG_16K
        
        return (model,)
