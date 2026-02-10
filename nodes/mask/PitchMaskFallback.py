import torch

class PitchMaskFallback:
    """
    Pitch: Retourn un masque Plein si vide en entrée. Retourne le masque original si non vide.
    
    Ce noeud verifie si le masque en entree est entierement vide (noir).
    - Si OUI (vide) : Il retourne un masque entierement blanc (plein).
    - Si NON (contient quelque chose) : Il retourne le masque original tel quel.
    
    Utile pour s'assurer qu'une zone est traitee meme si la detection a echoue.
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
