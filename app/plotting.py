'''
This file was written with help from Claude Sonnet 4.6
'''
import pandas as pd
from config import *
import matplotlib.pyplot as plt
from pathlib import Path

def plot_metrics(csv_path, output_path, metrics):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    fig, ax = plt.subplots(figsize=(8, 4))

    for m in metrics:
        col = m['col']
        label = m.get('label', col)
        ax.plot(df['epoch'], df[col], label=label,
                linewidth=m.get('width', 1.5), linestyle=m.get('style', '-'))

        best_idx = df[col].idxmax()
        best_x = df['epoch'][best_idx]
        best_y = df[col][best_idx]
        ax.scatter(best_x, best_y, color='red', zorder=5)
        ax.annotate(f"{best_y:.3f}", xy=(best_x, best_y),
                    xytext=(5, 5), textcoords='offset points', fontsize=8, color='red')

    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + (y_max - y_min) * 0.1)

    ax.scatter([], [], color='red', label='Best value')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Value')
    ax.set_title('YOLOv26l Detection Model Validation Performance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    full_path = output_path / '_'.join([i['label'] for i in metrics])
    plt.savefig(full_path, dpi=300)
    print(f"Saved to {full_path}")

def get_best_epoch(csv_path, metric="metrics/mAP50(B)"):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    best_idx = df[metric].idxmax()
    best_epoch = int(df['epoch'][best_idx]) + 1
    best_value = df[metric][best_idx]
    print(f"Best epoch: {best_epoch} ({metric}: {best_value:.4f})")
    return best_epoch

# Usage

if __name__ == "__main__":
    get_best_epoch(BASE_DIR / "runs" / "train" / "results.csv")
    get_best_epoch(BASE_DIR / "runs-seg" / "train" / "results.csv")


    # base = BASE_DIR / "runs" / "train"
    # csv  = base / "results.csv"

    # plot_metrics(
    #     csv, base,
    #     metrics=[
    #         {"col": "metrics/mAP50(B)",    "label": "mAP50"},
    #         {"col": "metrics/mAP50-95(B)", "label": "mAP50-95"},
    #     ]
    # )

    # plot_metrics(
    #     csv, base,
    #     metrics=[
    #         {"col": "metrics/precision(B)", "label": "Precision"},
    #         {"col": "metrics/recall(B)",    "label": "Recall"},
    #     ]
# )