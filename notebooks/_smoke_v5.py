"""Local smoke-run of notebook v5: execute all code cells in one namespace (no notebook kernel needed)."""
import json
import os
import sys
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")

ROOT = "/opt/data/kaggle-novartis-breastcancer"
nb = json.load(open(f"{ROOT}/notebooks/novartis_breastcancer_v5.ipynb"))
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/src")

ns = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    print(f"\n=== cell {i} ===", flush=True)
    try:
        exec(compile(src, f"<cell{i}>", "exec"), ns)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
print("\n=== SMOKE DONE OK ===")
