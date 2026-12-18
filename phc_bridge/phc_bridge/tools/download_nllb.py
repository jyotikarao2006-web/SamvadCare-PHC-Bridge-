"""Downloads the translation model once (about 2.5 GB) so the first doctor message is not slow."""
import os
from huggingface_hub import snapshot_download

name = os.environ.get("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
print("Downloading", name, "- this takes a while on a slow connection...")
print("Saved to:", snapshot_download(name, allow_patterns=["*.json", "*.model", "*.bin", "*.txt", "*.safetensors"]))
print("Done.")
