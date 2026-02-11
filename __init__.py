# Importation des mappings depuis le fichier du noeud
from .pitch_custom_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Exposer les mappings pour la découverte par ComfyUI
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

# Information de version
__version__ = "1.0.0"

print("Successfully loaded PitchCustomNodes")

