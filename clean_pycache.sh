#!/bin/bash
# Supprimer récursivement tous les dossiers __pycache__ depuis le répertoire courant
find . -type d -name "__pycache__" -exec rm -rf {} +
echo "Nettoyage récursif des dossiers __pycache__ terminé."
