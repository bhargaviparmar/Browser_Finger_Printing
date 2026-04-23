import os

folders = [
    "data/raw",
    "data/processed",
    "logs/browser",
    "logs/network",
    "outputs/models",
    "outputs/figures"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Project environment ready")
