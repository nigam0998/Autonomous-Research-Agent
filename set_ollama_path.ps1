# This script sets the OLLAMA_MODELS environment variable to a custom drive.
# Run this in PowerShell.

$targetDrive = Read-Host "Enter the drive letter you want to use (e.g., D or E)"
$targetPath = "$($targetDrive):\ollama_models"

# Create the directory
New-Item -ItemType Directory -Force -Path $targetPath

# Set the environment variable permanently for the user
[System.Environment]::SetEnvironmentVariable('OLLAMA_MODELS', $targetPath, 'User')

Write-Host "✅ Success! Ollama will receiving models at $targetPath"
Write-Host "⚠️ Please restart Ollama (Quit from taskbar and open again) for this to take effect."
