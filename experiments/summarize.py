"""Print runs/eval/*.json as a table (markdown by default, --latex for the paper)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
latex = "--latex" in sys.argv
rows = [json.loads(p.read_text()) for p in sorted((ROOT / "runs" / "eval").glob("*.json"))]

cols = ["Method", "AP50", "AP", "AP50 (agn.)", "AP (agn.)", "s/img", "VRAM GB"]
if not latex:
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for r in rows:
    ca, cg = r["class_aware"], r["class_agnostic"]
    vram = f"{r['peak_vram_gb']:.1f}" if r["peak_vram_gb"] is not None else "-"
    cells = [r["name"], f"{ca.get('AP50', 0):.3f}", f"{ca.get('AP', 0):.3f}",
             f"{cg.get('AP50', 0):.3f}", f"{cg.get('AP', 0):.3f}", f"{r['sec_per_image']:.2f}", vram]
    print(" & ".join(cells).replace("_", r"\_") + r" \\" if latex else "| " + " | ".join(cells) + " |")
