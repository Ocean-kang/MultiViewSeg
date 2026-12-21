"""Read-only Step18 integration aid. Run from repository root."""
import re
import sys
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
subprocess.run([sys.executable, "-B", str(here/"test_cluster.py")], check=True)
base = Path("src/ovss/attention_consensus")
if not base.is_dir():
    sys.exit("Run from the ConsensusAlign repository root.")
if not (base/"e2_t3").is_dir():
    sys.exit("No e2_t3 directory found. Check repository version.")
sources = [p for p in sorted(base.rglob("*.py")) if "hisd" in str(p).lower()]
if not sources:
    sys.exit("Step18 HISD not found. Check that its source is installed.")
for p in sorted(base.rglob("run.sh")):
    if "hisd" in str(p).lower() or p.parent.name == "e2_t3":
        print(p)
pattern = re.compile(r"^\s*def |selected|select_|head_features|head_views|visual_views|vision_views|train_idx|val_idx|torch.load|np.load", re.I)
for p in sources:
    print(f"\n--- {p} ---")
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if pattern.search(line):
            print(f"{i:4}  {line.strip()[:170]}")
print("Inspect the listed sites for 12->5 feature construction and validation. No training ran.")
