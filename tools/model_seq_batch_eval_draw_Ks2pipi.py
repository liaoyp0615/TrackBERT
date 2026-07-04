import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from io import StringIO
import os

distinct_colors = [
    '#FF0000', '#FFA500', '#FFFF00', '#008000', '#00FFFF',
    '#0000FF', '#800080', '#FFC0CB', '#000000', '#A52A2A'
]

def read_pred_file(file_path):
    """读取预测文件，返回 (DataFrame, decay_length)。跳过 decay_length: 行。"""
    column_names = [
        'trackIndex', 'layer', 'wire', 'localLayer', 'sLayer',
        'rawDriftDist', 'rawDriftDistErr', 'middleX', 'middleY'
    ]
    decay_length = -1.0
    data_lines = []
    with open(file_path, 'r') as fh:
        for line in fh:
            if line.startswith('decay_length:'):
                try:
                    decay_length = float(line.strip().split(':')[1])
                except ValueError:
                    pass
            else:
                data_lines.append(line)
    df = pd.read_csv(
        StringIO(''.join(data_lines)),
        sep=r'\s+|,',
        header=None,
        names=column_names,
        engine='python'
    )
    return df, decay_length


def compute_track_metrics(df):
    """从DataFrame提取SEP分割的预测轨道列表和真实轨道列表，计算匹配指标。"""
    sep_rows = df[
        (df['trackIndex'] == 999.0) &
        (df['layer'] == 999.0) &
        (df['wire'] == 999.0)
    ].index.tolist()
    has_sep = len(sep_rows) > 0
    noise = pd.DataFrame()
    track_list = []

    if has_sep:
        parts = []
        prev = 0
        for s in sep_rows:
            parts.append((prev, s))
            prev = s + 1
        parts.append((prev, len(df)))

        if parts[0][0] < parts[0][1]:
            noise = df.iloc[parts[0][0]:parts[0][1]]
            noise = noise.drop_duplicates(subset=['layer', 'wire'])

        for s, e in parts[1:]:
            if s >= e:
                continue
            seg = df.iloc[s:e]
            seg = seg[seg['trackIndex'] != 999.0]
            seg = seg.drop_duplicates(subset=['layer', 'wire'])
            if len(seg) > 0:
                track_list.append(seg)
    else:
        noise = df.copy().drop_duplicates(subset=['layer', 'wire'])

    true_unique = df.drop_duplicates(subset=['layer', 'wire'])
    true_track_ids = sorted([t for t in true_unique['trackIndex'].unique() if t >= 1 and t != 999.0])
    true_tracks = []
    for tid in true_track_ids:
        t = true_unique[true_unique['trackIndex'] == tid]
        if len(t) >= 3:
            true_tracks.append(t)

    track_metrics = []
    used_true_indices = set()
    for p_idx, pred in enumerate(track_list):
        best_true_idx = -1
        best_eff = 0.0
        best_eff_err = 0.0
        best_pur = 0.0
        best_pur_err = 0.0
        best_match = False
        for t_idx, true in enumerate(true_tracks):
            if t_idx in used_true_indices:
                continue
            common = pred.merge(true[['layer', 'wire']], on=['layer', 'wire'], how='inner')
            n_match = len(common)
            n_pred = len(pred)
            n_true = len(true)
            if n_pred == 0 or n_true == 0:
                continue
            pur = n_match / n_pred
            eff = n_match / n_true
            if pur > 0.5 and eff > 0.2 and n_match >= 6:
                best_true_idx = t_idx
                best_pur = pur
                best_pur_err = np.sqrt(pur * (1 - pur) / n_pred)
                best_eff = eff
                best_eff_err = np.sqrt(eff * (1 - eff) / n_true)
                best_match = True
        if best_match:
            used_true_indices.add(best_true_idx)
        track_metrics.append({
            'n_pred': len(pred),
            'n_true': len(true_tracks[best_true_idx]) if best_true_idx >= 0 else 0,
            'pred_idx': p_idx,
            'eff': best_eff,
            'eff_err': best_eff_err,
            'pur': best_pur,
            'pur_err': best_pur_err,
            'matched': best_match,
            'matched_true_df': true_tracks[best_true_idx] if best_match else None
        })

    return noise, track_list, true_tracks, track_metrics, has_sep


def process_file_and_plot(file_path, pdf, is_data=False):
    try:
        df, decay_length = read_pred_file(file_path)
    except Exception as e:
        print(f"Read failed {file_path}: {e}")
        return None

    noise, track_list, true_tracks, track_metrics, has_sep = compute_track_metrics(df)

    # ===================== 绘制单事例圆形图 =====================
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Circle((0, 0), 0.81, fill=False, color='black', alpha=0.5))
    ax.add_patch(Circle((0, 0), 0.06, fill=False, color='black', alpha=0.5))

    if not noise.empty:
        ax.scatter(noise['middleX']/100, noise['middleY']/100,
                   color='gray', marker='.', s=25, alpha=0.7, label=f'noise ({len(noise)})')

    for i, t in enumerate(track_list):
        color = distinct_colors[i % len(distinct_colors)]
        tm = track_metrics[i] if i < len(track_metrics) else None

        if tm and tm['matched'] and tm['matched_true_df'] is not None:
            true_t = tm['matched_true_df']
            correct = t.merge(true_t[['layer', 'wire']], on=['layer', 'wire'], how='inner')
            merged_l = t.merge(true_t[['layer', 'wire']], on=['layer', 'wire'], how='left', indicator=True)
            wrong = merged_l[merged_l['_merge'] == 'left_only'].drop(columns=['_merge'])
            merged_r = true_t.merge(t[['layer', 'wire']], on=['layer', 'wire'], how='left', indicator=True)
            missed = merged_r[merged_r['_merge'] == 'left_only'].drop(columns=['_merge'])
            if not correct.empty:
                ax.scatter(correct['middleX']/100, correct['middleY']/100,
                           color=color, marker='.', s=20)
                ax.scatter(correct['middleX']/100, correct['middleY']/100,
                           facecolors='none', edgecolors=color, marker='o', s=25, linewidth=1.0,
                           label=f'T{i+1} correct ({len(correct)})')
            if not wrong.empty:
                ax.scatter(wrong['middleX']/100, wrong['middleY']/100,
                           color=color, marker='x', s=25, linewidths=1.2,
                           label=f'T{i+1} wrong ({len(wrong)})')
            if not missed.empty:
                ax.scatter(missed['middleX']/100, missed['middleY']/100,
                           color=color, marker='^', s=25, alpha=0.4,
                           label=f'T{i+1} missed ({len(missed)})')
        else:
            ax.scatter(t['middleX']/100, t['middleY']/100,
                       color=color, marker='x', s=25, linewidths=1.2,
                       label=f'T{i+1} unmatched ({len(t)})')

    ax.set_xlim(-0.81, 0.81)
    ax.set_ylim(-0.81, 0.81)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'File: {os.path.basename(file_path)}\ndecay_length={decay_length:.2f} cm', fontsize=9)
    ax.legend(fontsize=7, loc='upper right')

    if (has_sep or is_data) and track_metrics:
        text_lines = []
        for i, tm in enumerate(track_metrics):
            text_lines.append(f'Track {i+1}: $\\varepsilon={tm["eff"]*100:.2f}\\pm{tm["eff_err"]*100:.2f}$%, $p={tm["pur"]*100:.2f}\\pm{tm["pur_err"]*100:.2f}$%')
        ax.text(-0.77, 0.78, '\n'.join(text_lines), fontsize=8, weight='bold', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.4))

    pdf.savefig(fig)
    plt.close()

    if has_sep or is_data:
        # 事例级别：所有轨道都匹配则视为重建成功 并且 每个事例有且仅有两个track
        event_found = all(tm['matched'] for tm in track_metrics) and len(track_list) == 2 if track_metrics else False
        avg_eff = np.mean([tm['eff'] for tm in track_metrics]) if track_metrics else 0.0
        avg_pur = np.mean([tm['pur'] for tm in track_metrics]) if track_metrics else 0.0
        # event_found = all(tm['matched'] for tm in track_metrics) if track_metrics else False
        # avg_eff = np.mean([tm['eff'] for tm in track_metrics]) if track_metrics else 0.0
        # avg_pur = np.mean([tm['pur'] for tm in track_metrics]) if track_metrics else 0.0
        return {
            'filename': os.path.basename(file_path),
            'decay_length': decay_length,
            'n_pred': len(track_list),
            'n_true': len(true_tracks),
            'metrics': track_metrics,
            'event_found': event_found,
            'avg_eff': avg_eff,
            'avg_pur': avg_pur,
        }
    else:
        print(f" -> Pure noise: {os.path.basename(file_path)}")
        return None


def plot_eff_vs_decay_length(all_metrics, dist_pdf, bin_width=2.0):
    """按 decay_length 分箱，绘制效率和纯度随衰变长度的变化图。"""
    if not all_metrics:
        return

    dls = np.array([m['decay_length'] for m in all_metrics])
    avg_effs = np.array([m['avg_eff'] for m in all_metrics])
    avg_purs = np.array([m['avg_pur'] for m in all_metrics])
    event_founds = np.array([m['event_found'] for m in all_metrics], dtype=float)

    # 只使用有效 decay_length（>= 0）的事例
    valid = dls >= 0
    dls = dls[valid]
    avg_effs = avg_effs[valid]
    avg_purs = avg_purs[valid]
    event_founds = event_founds[valid]

    if len(dls) == 0:
        print("No valid decay_length found, skipping eff vs decay_length plot.")
        return

    dl_min = 0.0
    dl_max = np.ceil(dls.max() / bin_width) * bin_width
    edges = np.arange(dl_min, dl_max + bin_width, bin_width)
    centers = (edges[:-1] + edges[1:]) / 2

    bin_eff = []
    bin_pur = []
    bin_event_eff = []
    bin_eff_err = []
    bin_pur_err = []
    bin_event_eff_err = []
    bin_counts = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (dls >= lo) & (dls < hi)
        n = mask.sum()
        bin_counts.append(n)
        if n == 0:
            bin_eff.append(np.nan)
            bin_pur.append(np.nan)
            bin_event_eff.append(np.nan)
            bin_eff_err.append(np.nan)
            bin_pur_err.append(np.nan)
            bin_event_eff_err.append(np.nan)
        else:
            e = avg_effs[mask].mean()
            p = avg_purs[mask].mean()
            ef = event_founds[mask].mean()
            bin_eff.append(e)
            bin_pur.append(p)
            bin_event_eff.append(ef)
            # 误差：轨道效率/纯度用标准误差，事例效率用二项分布误差
            bin_eff_err.append(avg_effs[mask].std() / np.sqrt(n) if n > 1 else 0)
            bin_pur_err.append(avg_purs[mask].std() / np.sqrt(n) if n > 1 else 0)
            bin_event_eff_err.append(np.sqrt(ef * (1 - ef) / n))

    bin_eff = np.array(bin_eff)
    bin_pur = np.array(bin_pur)
    bin_event_eff = np.array(bin_event_eff)
    bin_counts = np.array(bin_counts)

    fig, axes = plt.subplots(3, 1, figsize=(8, 12))
    fig.suptitle(f'Performance vs Ks Decay Length  (bin width = {bin_width} cm)', fontsize=13)

    # --- 子图1：轨道平均效率 ---
    ax = axes[0]
    valid_bins = ~np.isnan(bin_eff)
    xerr = bin_width / 2
    ax.errorbar(centers[valid_bins], bin_eff[valid_bins],
                xerr=xerr, yerr=np.array(bin_eff_err)[valid_bins],
                fmt='o-', color='#1f77b4', capsize=4, label='Avg track efficiency')
    ax.errorbar(centers[valid_bins], bin_pur[valid_bins],
                xerr=xerr, yerr=np.array(bin_pur_err)[valid_bins],
                fmt='s--', color='#ff7f0e', capsize=4, label='Avg track purity')
    ax.set_ylabel('Efficiency / Purity')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(edges[0], edges[-1])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title('Track-level Efficiency & Purity vs Decay Length')

    # --- 子图2：事例级重建效率 ---
    ax = axes[1]
    ax.errorbar(centers[valid_bins], bin_event_eff[valid_bins],
                xerr=xerr, yerr=np.array(bin_event_eff_err)[valid_bins],
                fmt='D-', color='#2ca02c', capsize=4, label='Event reconstruction efficiency')
    ax.set_ylabel('Event Efficiency')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(edges[0], edges[-1])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title('Event-level Reconstruction Efficiency vs Decay Length')

    # --- 子图3：各箱事例数 ---
    ax = axes[2]
    ax.bar(centers, bin_counts, width=bin_width * 0.8, color='#9467bd', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Ks Decay Length (cm)')
    ax.set_ylabel('# Events')
    ax.set_xlim(edges[0], edges[-1])
    ax.grid(alpha=0.3, axis='y')
    ax.set_title('Event Count per Bin')

    plt.tight_layout()
    dist_pdf.savefig(fig)
    plt.close()

    # 打印统计
    print(f"\n{'='*60}")
    print(f"{'Decay Length Bin':>20}  {'N':>5}  {'Track Eff':>10}  {'Track Pur':>10}  {'Event Eff':>10}")
    print(f"{'-'*60}")
    for lo, hi, n, e, p, ef in zip(edges[:-1], edges[1:], bin_counts,
                                    bin_eff, bin_pur, bin_event_eff):
        if np.isnan(e):
            print(f"  [{lo:5.1f}, {hi:5.1f}) cm  {n:5d}  {'--':>10}  {'--':>10}  {'--':>10}")
        else:
            print(f"  [{lo:5.1f}, {hi:5.1f}) cm  {n:5d}  {e*100:9.1f}%  {p*100:9.1f}%  {ef*100:9.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', default='output_Ks2pipi.pdf')
    parser.add_argument('--max-files', type=int, default=None)
    parser.add_argument('--data', type=bool, default=False, help='is data or MC (default: False)')
    parser.add_argument('--bin-width', type=float, default=4.0,
                        help='decay_length 分箱宽度（cm），默认 4.0')
    parser.add_argument('--no-event-plots', action='store_true',
                        help='跳过单事例圆形图，只输出统计图（处理大量文件时更快）')
    args = parser.parse_args()

    is_data = args.data
    files = args.input if args.max_files is None else args.input[:args.max_files]
    all_metrics = []

    with PdfPages(args.output) as pdf:
        for f in files:
            print(f'Processing: {f}')
            if args.no_event_plots:
                try:
                    df, decay_length = read_pred_file(f)
                    _, track_list, true_tracks, track_metrics, has_sep = compute_track_metrics(df)
                    if has_sep or is_data:
                        event_found = all(tm['matched'] for tm in track_metrics) and len(track_list) == 2 if track_metrics else False
                        avg_eff = np.mean([tm['eff'] for tm in track_metrics]) if track_metrics else 0.0
                        avg_pur = np.mean([tm['pur'] for tm in track_metrics]) if track_metrics else 0.0
                        # event_found = all(tm['matched'] for tm in track_metrics) if track_metrics else False
                        # avg_eff = np.mean([tm['eff'] for tm in track_metrics]) if track_metrics else 0.0
                        # avg_pur = np.mean([tm['pur'] for tm in track_metrics]) if track_metrics else 0.0
                        all_metrics.append({
                            'filename': os.path.basename(f),
                            'decay_length': decay_length,
                            'n_pred': len(track_list),
                            'n_true': len(true_tracks),
                            'metrics': track_metrics,
                            'event_found': event_found,
                            'avg_eff': avg_eff,
                            'avg_pur': avg_pur,
                        })
                except Exception as e:
                    print(f"  Failed: {e}")
            else:
                m = process_file_and_plot(f, pdf, is_data)
                if m:
                    all_metrics.append(m)

    dist_file = os.path.splitext(args.output)[0] + '_eff_vs_dl.pdf'
    with PdfPages(dist_file) as dist_pdf:
        plot_eff_vs_decay_length(all_metrics, dist_pdf, bin_width=args.bin_width)

    print(f'\nDone: {args.output}')
    print(f'Eff vs decay_length: {dist_file}')
    print(f'Total events processed: {len(all_metrics)}')

if __name__ == '__main__':
    main()
