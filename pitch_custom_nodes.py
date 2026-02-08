import torch

class PitchMaskFallback:
    """
    Un noeud pour ComfyUI qui gere les masques vides.
    Si le masque d'entree est vide (tout noir), retourne un masque plein (tout blanc).
    Sinon, retourne le masque original.
    """
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "process_mask"
    CATEGORY = "Pitch"

    def process_mask(self, mask):
        """
        Traite le masque : si vide, retourne un masque plein.
        """
        print(f"[PitchMaskFallback] Input - shape: {mask.shape}, dtype: {mask.dtype}, device: {mask.device}")

        # Travailler sur CPU pour eviter les problemes CUDA
        original_device = mask.device
        mask = mask.cpu().float().clone()

        # Gestion des dimensions (2D ou 3D)
        start_dim = mask.dim()
        if start_dim == 2:
            mask = mask.unsqueeze(0)

        # Verification si le masque est vide
        try:
            max_val = mask.max().item()
            is_empty = (max_val == 0)
            print(f"[PitchMaskFallback] max_val: {max_val}, is_empty: {is_empty}")
        except Exception as e:
            print(f"[PitchMaskFallback] Erreur: {e}")
            is_empty = True

        # Traitement
        if is_empty:
            result_mask = torch.ones_like(mask)
        else:
            result_mask = mask

        # Restaurer les dimensions si necessaire
        if start_dim == 2:
            result_mask = result_mask.squeeze(0)

        print(f"[PitchMaskFallback] Output - shape: {result_mask.shape}")
        return (result_mask,)


class PitchMaskAreaCondition:
    """
    Un noeud qui verifie si l'aire du masque est inferieure a un seuil.
    Si oui, retourne le masque original.
    Sinon, retourne un masque plein (tout blanc).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "threshold_percent": ("FLOAT", {
                    "default": 10.0,
                    "min": 0.0,
                    "max": 100.0,
                    "step": 0.1,
                    "display": "number"
                }),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "process"
    CATEGORY = "Pitch"

    def process(self, mask, threshold_percent):
        """
        Calcule le pourcentage de surface du masque et applique la condition.
        """
        # Cloner pour eviter de modifier l'original
        mask = mask.clone()

        # Gestion des dimensions
        start_dim = mask.dim()
        if start_dim == 2:
            mask = mask.unsqueeze(0)

        # Calcul du pourcentage de surface
        try:
            total_pixels = mask.numel()
            if total_pixels == 0:
                current_percent = 0.0
            else:
                mask_pixels = torch.count_nonzero(mask).item()
                current_percent = (mask_pixels / total_pixels) * 100.0
        except Exception as e:
            print(f"[PitchMaskAreaCondition] Erreur: {e}")
            current_percent = 0.0

        # Traitement conditionnel
        if current_percent < threshold_percent:
            result_mask = mask
        else:
            result_mask = torch.ones_like(mask)

        # Restaurer les dimensions
        if start_dim == 2:
            result_mask = result_mask.squeeze(0)

        return (result_mask.float(),)


NODE_CLASS_MAPPINGS = {
    "PitchMaskFallback": PitchMaskFallback,
    "PitchMaskAreaCondition": PitchMaskAreaCondition
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PitchMaskFallback": "Pitch Mask Fallback",
    "PitchMaskAreaCondition": "Pitch Mask Area Condition"
}
