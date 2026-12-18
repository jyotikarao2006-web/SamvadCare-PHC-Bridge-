"""Registers the fine-tuned Gemma .gguf in Ollama under the name 'phc-gemma'."""
import subprocess
import sys
from pathlib import Path

models = Path(__file__).resolve().parent.parent / "models"
ggufs = sorted(g for g in models.glob("*.gguf") if "mmproj" not in g.name)
if not ggufs:
    sys.exit(f"No .gguf file found in {models}. Copy gemma-3-4b-it.Q4_K_M.gguf there first.")
modelfile = models / "Modelfile"
modelfile.write_text(
    f'FROM {ggufs[0]}\n'
    'TEMPLATE """<start_of_turn>user\n{{ .Prompt }}<end_of_turn>\n<start_of_turn>model\n"""\n'
    'PARAMETER stop "<end_of_turn>"\nPARAMETER temperature 0\n', encoding="utf-8")
print("Using:", ggufs[0])
try:
    subprocess.run(["ollama", "create", "phc-gemma", "-f", str(modelfile)], check=True)
except FileNotFoundError:
    sys.exit("Ollama is not installed. Install it from https://ollama.com, restart this window, and run again.")
print("\nDone. 'phc-gemma' is ready. The app finds it automatically.")
