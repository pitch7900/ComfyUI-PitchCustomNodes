# Supprimer récursivement tous les dossiers __pycache__ depuis le répertoire courant (y compris dans les dossiers cachés)
Get-ChildItem -Path . -Recurse -Directory -Filter "__pycache__" -Force | Remove-Item -Recurse -Force
Write-Host "Nettoyage récursif des dossiers __pycache__ terminé."
