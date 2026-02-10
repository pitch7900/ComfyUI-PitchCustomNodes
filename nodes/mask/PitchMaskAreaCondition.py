import torch

class PitchMaskAreaCondition:
    """
    Pitch: Masque Plein Si Trop Grand (Surface > Seuil)
    
    Ce noeud calcule le pourcentage de l'image couvert par le masque.
    - Si la couverture est INFERIEURE au seuil (%) : Garde le masque original.
    - Si la couverture est SUPERIEURE au seuil (%) : Remplace par un masque entierement blanc.
    
    Utile pour basculer sur un traitement global de l'image si la zone detectee devient trop etendue.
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
        Calcule le pourcentage de surface du masque et compare au seuil.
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
