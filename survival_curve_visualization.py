import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, glob, warnings, argparse

# Command Line Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, help='Path to a survival curve CSV file, or a directory of them')
parser.add_argument('--output_dir', default='output/png', help='Directory to save the output plots')
args = parser.parse_args()

DATA = args.data
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Library Setup
warnings.filterwarnings("ignore")

# Plot Survival Curve
def plot_survival_curve(
        time, s_median, s_lower, s_upper,
        title=None,
        xlabel='Time Since Time Zero (Months; Time Zero = Diagnosis + 1 Month)',
        xlim=[0, 120],
        xticks=np.arange(0, 121, 12),
        ylabel='Spinal Metastasis-Free Probability',
        ylim=[0, 1],
        yticks=np.arange(0, 1.1, 0.1),
        plot_median_surv=True,
        ax=None
    ):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    ax.step(time, s_median, where='post', label='Predicted Probability')
    ax.fill_between(time, s_lower, s_upper, step='post', alpha=0.3, label='95% CI')
    if title: ax.set_title(title)
    ax.set_xlabel(xlabel); ax.set_xlim(xlim); ax.set_xticks(xticks)
    ax.set_ylabel(ylabel); ax.set_ylim(ylim); ax.set_yticks(yticks)
    ax.grid(alpha=0.4)

    if plot_median_surv:
        ax.axhline(0.5, color='red', linestyle='--', lw=1)

    ax.legend(loc='upper right')
    return ax

# Main
if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(DATA, '*.csv'))) if os.path.isdir(DATA) else [DATA]
    files = [f for f in files if os.path.basename(f) != 'summary.csv']
    for f in files:
        df = pd.read_csv(f)
        _, ax = plt.subplots(figsize=(6, 4))
        plot_survival_curve(time=df['time'], s_median=df['S_median'], s_lower=df['S_lower'], s_upper=df['S_upper'],
                            title=os.path.basename(f).replace('.csv', ''), ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, os.path.basename(f).replace('.csv', '.png')), dpi=300)
        plt.close()
        print(f'saved: {os.path.join(OUTPUT_DIR, os.path.basename(f).replace(".csv", ".png"))}')
