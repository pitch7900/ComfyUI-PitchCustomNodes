from .nodes.mask.PitchMaskFallback import PitchMaskFallback
from .nodes.mask.PitchMaskAreaCondition import PitchMaskAreaCondition
from .nodes.audio.PitchMMAudioModelLoader import PitchMMAudioModelLoader
from .nodes.audio.PitchMMAudioFeatureUtilsLoader import PitchMMAudioFeatureUtilsLoader, PitchMMAudioVoCoderLoader
from .nodes.audio.PitchMMAudioSampler import PitchMMAudioSampler


NODE_CLASS_MAPPINGS = {
    "PitchMaskFallback": PitchMaskFallback,
    "PitchMaskAreaCondition": PitchMaskAreaCondition,
    "PitchMMAudioModelLoader": PitchMMAudioModelLoader,
    "PitchMMAudioFeatureUtilsLoader": PitchMMAudioFeatureUtilsLoader,
    "PitchMMAudioVoCoderLoader": PitchMMAudioVoCoderLoader,
    "PitchMMAudioSampler": PitchMMAudioSampler
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PitchMaskFallback": "Pitch Masque Plein si Vide",
    "PitchMaskAreaCondition": "Pitch Masque Plein si Surface Trop Grande",
    "PitchMMAudioModelLoader": "Pitch MMAudio Model Loader",
    "PitchMMAudioFeatureUtilsLoader": "Pitch MMAudio Feature Utils Loader",
    "PitchMMAudioVoCoderLoader": "Pitch MMAudio VoCoder Loader",
    "PitchMMAudioSampler": "Pitch MMAudio Sampler"
}
