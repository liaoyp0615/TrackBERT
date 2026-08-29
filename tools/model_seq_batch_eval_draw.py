import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
import os
import tempfile
import shutil
from multiprocessing import Pool, cpu_count
import PyPDF2
from io import StringIO

# 柔和色板（低饱和度）
# distinct_colors = [
#     '#1f77b4',  # 深蓝
#     '#ff7f0e',  # 橙
#     '#2ca02c',  # 翠绿
#     '#d62728',  # 正红
#     '#9467bd',  # 紫
#     '#8c564b',  # 棕
#     '#e377c2',  # 粉红
#     '#7f7f7f',  # 中灰
#     '#bcbd22',  # 黄绿
#     '#17becf'   # 青蓝
# ]

# distinct_colors = [
#     '#E69F00',  # 橙黄
#     '#56B4E9',  # 天蓝
#     '#009E73',  # 蓝绿
#     '#F0E442',  # 亮黄
#     '#0072B2',  # 深蓝
#     '#D55E00',  # 朱红
#     '#CC79A7',  # 紫粉
#     '#999999',  # 灰
#     '#661100',  # 深褐
#     '#882255'   # 酒红
# ]

distinct_colors = [
    '#D32F2F',  # 正红 (R)
    '#1976D2',  # 纯蓝 (B)
    '#388E3C',  # 翠绿 (G)
    '#F57C00',  # 亮橙 (O)
    '#7B1FA2',  # 深紫 (P)
    '#C2185B',  # 玫红/品红 (Hot Pink)
    '#00796B',  # 墨绿/蓝绿 (Teal)
    '#5D4037',  # 深棕 (Brown)
    '#546E7A',  # 蓝灰 (Slate)
    '#283593'   # 靛蓝 (Indigo)
]


def process_file_and_plot(file_path, output_pdf_path, is_data=False):
    """
    处理单个文件，生成轨道图并保存到 output_pdf_path。
    返回事件指标字典（所有字段均为可序列化的基本类型）。
    """
    column_names = [
        'trackIndex', 'layer', 'wire', 'localLayer', 'sLayer',
        'rawDriftDist', 'rawDriftDistErr', 'middleX', 'middleY'
    ]

    try:
        # 读取文件，分离元数据
        decay_length = None
        is_barrel = None
        data_lines = []
        with open(file_path, 'r') as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith('decay_length:'):
                    try:
                        decay_length = float(stripped.split(':', 1)[1])
                    except (ValueError, IndexError):
                        pass
                elif stripped.startswith('is_barrel:'):
                    try:
                        is_barrel = int(stripped.split(':', 1)[1])
                    except (ValueError, IndexError):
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
    except Exception as e:
        print(f"Read failed {file_path}: {e}")
        return None

    # ---- 添加 hit_key 列以加速集合运算 ----
    df['hit_key'] = list(zip(df['layer'], df['wire']))

    # ---- 查找 SEP 行 ----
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
        noise = df.copy()
        noise = noise.drop_duplicates(subset=['layer', 'wire'])

    # ---- 提取真实轨道 ----
    true_unique = df.drop_duplicates(subset=['layer', 'wire'])
    true_track_ids = sorted([t for t in true_unique['trackIndex'].unique() if t >= 1 and t != 999.0])
    true_tracks = []
    for tid in true_track_ids:
        t = true_unique[true_unique['trackIndex'] == tid]
        if len(t) >= 3:
            true_tracks.append(t)

    # ---- 构建 hit->true 映射 ----
    hit_to_true = {}
    for t_idx, true_df in enumerate(true_tracks):
        for key in true_df['hit_key']:
            hit_to_true[key] = t_idx

    true_hits_sets = [set(t['hit_key']) for t in true_tracks]
    pred_hits_sets = [set(t['hit_key']) for t in track_list]

    # ---- 多对多匹配（字典加速） ----
    track_metrics = []
    used_true_indices = set()

    for p_idx, pred in enumerate(track_list):
        pred_set = pred_hits_sets[p_idx]
        best_true_idx = -1
        best_n_match = 0

        # 统计每个真实轨道在预测中的命中数
        true_counts = {}
        for key in pred_set:
            t_idx = hit_to_true.get(key)
            if t_idx is not None and t_idx not in used_true_indices:
                true_counts[t_idx] = true_counts.get(t_idx, 0) + 1

        for t_idx, n_match in true_counts.items():
            n_true = len(true_tracks[t_idx])
            n_pred = len(pred_set)
            eff = n_match / n_true
            pur = n_match / n_pred
            if pur > 0.5 and eff > 0.2 and n_match >= 6 and n_match > best_n_match:
                best_n_match = n_match
                best_true_idx = t_idx

        if best_true_idx != -1:
            used_true_indices.add(best_true_idx)
            n_match = best_n_match
            n_pred = len(pred_set)
            n_true = len(true_tracks[best_true_idx])
            pur = n_match / n_pred
            eff = n_match / n_true
            pur_err = np.sqrt(pur * (1 - pur) / n_pred) if n_pred > 0 else 0.0
            eff_err = np.sqrt(eff * (1 - eff) / n_true) if n_true > 0 else 0.0
            matched = True
            true_idx = best_true_idx
        else:
            n_match = 0
            pur = 0.0
            eff = 0.0
            pur_err = 0.0
            eff_err = 0.0
            matched = False
            true_idx = -1

        track_metrics.append({
            'pred_idx': p_idx,
            'eff': eff,
            'eff_err': eff_err,
            'pur': pur,
            'pur_err': pur_err,
            'matched': matched,
            'n_match': n_match,
            'true_idx': true_idx,
            'n_pred_hits': len(pred_set)   # 用于 fake 过滤
        })

    # ---- 全局指标（带误差） ----
    total_true_hits = sum(len(t) for t in true_tracks)
    total_pred_hits = sum(len(s) for s in pred_hits_sets)
    total_correct_hits = sum(tm['n_match'] for tm in track_metrics)
    matched_true_count = len(used_true_indices)
    total_true_tracks = len(true_tracks)

    # 修改 fake count：只计入预测总 hit 数 >=6 且 pur<0.5 的轨道
    clone_fake_count = sum(1 for tm in track_metrics
                           if tm['pur'] < 0.5 and tm['n_pred_hits'] >= 6)

    hit_efficiency = total_correct_hits / total_true_hits if total_true_hits > 0 else 0.0
    hit_purity = total_correct_hits / total_pred_hits if total_pred_hits > 0 else 0.0
    track_efficiency = matched_true_count / total_true_tracks if total_true_tracks > 0 else 0.0
    clone_fake_rate = clone_fake_count / total_true_tracks if total_true_tracks > 0 else 0.0

    # 误差计算
    hit_eff_err = np.sqrt(hit_efficiency * (1 - hit_efficiency) / total_true_hits) if total_true_hits > 0 else 0.0
    hit_pur_err = np.sqrt(hit_purity * (1 - hit_purity) / total_pred_hits) if total_pred_hits > 0 else 0.0
    track_eff_err = np.sqrt(track_efficiency * (1 - track_efficiency) / total_true_tracks) if total_true_tracks > 0 else 0.0
    fake_rate_err = np.sqrt(clone_fake_rate * (1 - clone_fake_rate) / total_true_tracks) if total_true_tracks > 0 else 0.0

    # ---- 绘图 ----
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Circle((0, 0), 0.81, fill=False, color='black', alpha=0.5))
    ax.add_patch(Circle((0, 0), 0.06, fill=False, color='black', alpha=0.5))

    if not noise.empty:
        ax.scatter(noise['middleX']/100, noise['middleY']/100,
                   color='gray', marker='.', s=25, alpha=0.7, label=f'noise ({len(noise)})')
    else:
        print(f" -> Empty noise: {os.path.basename(file_path)}")

    for i, pred_df in enumerate(track_list):
        color = distinct_colors[i % len(distinct_colors)]
        tm = track_metrics[i] if i < len(track_metrics) else None
        pred_set = pred_hits_sets[i]

        if tm and tm['matched'] and tm['true_idx'] != -1:
            true_set = true_hits_sets[tm['true_idx']]
            correct_keys = pred_set & true_set
            wrong_keys = pred_set - true_set
            missed_keys = true_set - pred_set

            if correct_keys:
                mask = pred_df['hit_key'].isin(correct_keys)
                correct_pts = pred_df[mask]
                ax.scatter(correct_pts['middleX']/100, correct_pts['middleY']/100,
                           color=color, marker='.', s=20)
                ax.scatter(correct_pts['middleX']/100, correct_pts['middleY']/100,
                           facecolors='none', edgecolors=color, marker='o', s=25, linewidth=1.0,
                           label=f'T{i+1} correct ({len(correct_pts)})')
            if wrong_keys:
                mask = pred_df['hit_key'].isin(wrong_keys)
                wrong_pts = pred_df[mask]
                ax.scatter(wrong_pts['middleX']/100, wrong_pts['middleY']/100,
                           color=color, marker='x', s=25, linewidths=1.2,
                           label=f'T{i+1} wrong ({len(wrong_pts)})')
            if missed_keys:
                true_df = true_tracks[tm['true_idx']]
                missed_mask = true_df['hit_key'].isin(missed_keys)
                missed_pts = true_df[missed_mask]
                ax.scatter(missed_pts['middleX']/100, missed_pts['middleY']/100,
                           color=color, marker='^', s=25, alpha=0.4,
                           label=f'T{i+1} missed ({len(missed_pts)})')
        else:
            ax.scatter(pred_df['middleX']/100, pred_df['middleY']/100,
                       color=color, marker='x', s=25, linewidths=1.2,
                       label=f'T{i+1} unmatched ({len(pred_df)})')

    ax.set_xlim(-0.81, 0.81)
    ax.set_ylim(-0.81, 0.81)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    title_str = f'File: {os.path.basename(file_path)}'
    if is_barrel is not None:
        title_str += f' | is_barrel: {is_barrel}'
    ax.set_title(title_str, fontsize=10)
    ax.legend(fontsize=7, loc='upper right')

    # ---- 显示指标（含误差） ----
    if (has_sep or is_data) and track_metrics:
        text_lines = []
        if decay_length is not None:
            text_lines.append(f'decay_length: {decay_length:.2f} cm')
        if is_barrel is not None:
            text_lines.append(f'is_barrel: {is_barrel}')

        for i, tm in enumerate(track_metrics):
            eps = tm['eff'] * 100
            eps_err = tm['eff_err'] * 100
            pur = tm['pur'] * 100
            pur_err = tm['pur_err'] * 100
            text_lines.append(f'Track {i+1}: $\\varepsilon={eps:.1f}$%, $p={pur:.1f}$%')
            # text_lines.append(f'Track {i+1}: $\\varepsilon={eps:.2f}\\pm{eps_err:.2f}$%, $p={pur:.2f}\\pm{pur_err:.2f}$%')
            # text_lines.append(f'Track {i+1}: ε={eps:.1f}±{eps_err:.1f}%, p={pur:.1f}±{pur_err:.1f}%')

        # 全局指标 + 误差
        # text_lines.append(f'Hit eff: {hit_efficiency*100:.1f}±{hit_eff_err*100:.1f}%')
        # text_lines.append(f'Hit pur: {hit_purity*100:.1f}±{hit_pur_err*100:.1f}%')
        # text_lines.append(f'Track eff: {track_efficiency*100:.1f}±{track_eff_err*100:.1f}%')
        # text_lines.append(f'Fake rate: {clone_fake_rate*100:.1f}±{fake_rate_err*100:.1f}%')

        full_text = '\n'.join(text_lines)
        ax.text(-0.77, 0.78, full_text, fontsize=7, weight='bold', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.4))

    # 保存单页PDF
    with PdfPages(output_pdf_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)

    # ---- 返回指标（含误差） ----
    return {
        'filename': os.path.basename(file_path),
        'is_barrel': is_barrel,
        'decay_length': decay_length,
        'n_pred': len(track_list),
        'n_true': len(true_tracks),
        'metrics': track_metrics,
        'hit_eff': hit_efficiency,
        'hit_eff_err': hit_eff_err,
        'hit_pur': hit_purity,
        'hit_pur_err': hit_pur_err,
        'track_eff': track_efficiency,
        'track_eff_err': track_eff_err,
        'fake_rate': clone_fake_rate,
        'fake_rate_err': fake_rate_err,
        'total_true_hits': total_true_hits,
        'total_pred_hits': total_pred_hits,
        'total_correct_hits': total_correct_hits,
        'matched_true_count': matched_true_count,
        'clone_fake_count': clone_fake_count
    }


def plot_summary(all_metrics, dist_pdf):
    """生成汇总页面，显示总体指标及误差"""
    if not all_metrics:
        return

    effs = []
    purs = []
    n_preds = []
    n_trues = []

    total_true_hits_sum = 0
    total_pred_hits_sum = 0
    total_correct_hits_sum = 0
    matched_true_count_sum = 0
    clone_fake_count_sum = 0
    total_true_tracks_sum = 0

    for m in all_metrics:
        n_preds.append(m['n_pred'])
        n_trues.append(m['n_true'])
        for tm in m['metrics']:
            effs.append(tm['eff'])
            purs.append(tm['pur'])
        total_true_hits_sum += m['total_true_hits']
        total_pred_hits_sum += m['total_pred_hits']
        total_correct_hits_sum += m['total_correct_hits']
        matched_true_count_sum += m['matched_true_count']
        clone_fake_count_sum += m['clone_fake_count']
        total_true_tracks_sum += m['n_true']

    overall_hit_eff = total_correct_hits_sum / total_true_hits_sum if total_true_hits_sum > 0 else 0.0
    overall_hit_pur = total_correct_hits_sum / total_pred_hits_sum if total_pred_hits_sum > 0 else 0.0
    overall_track_eff = matched_true_count_sum / total_true_tracks_sum if total_true_tracks_sum > 0 else 0.0
    overall_fake_rate = clone_fake_count_sum / total_true_tracks_sum if total_true_tracks_sum > 0 else 0.0

    # 总体误差
    oh_eff_err = np.sqrt(overall_hit_eff * (1 - overall_hit_eff) / total_true_hits_sum) if total_true_hits_sum > 0 else 0.0
    oh_pur_err = np.sqrt(overall_hit_pur * (1 - overall_hit_pur) / total_pred_hits_sum) if total_pred_hits_sum > 0 else 0.0
    oh_track_err = np.sqrt(overall_track_eff * (1 - overall_track_eff) / total_true_tracks_sum) if total_true_tracks_sum > 0 else 0.0
    oh_fake_err = np.sqrt(overall_fake_rate * (1 - overall_fake_rate) / total_true_tracks_sum) if total_true_tracks_sum > 0 else 0.0

    # 每个轨道的平均效率/纯度（带误差）
    mean_eff = np.mean(effs) if effs else 0.0
    mean_eff_err = np.sqrt(mean_eff * (1 - mean_eff) / len(effs)) if len(effs) > 0 else 0.0
    mean_pur = np.mean(purs) if purs else 0.0
    mean_pur_err = np.sqrt(mean_pur * (1 - mean_pur) / len(purs)) if len(purs) > 0 else 0.0

    fig = plt.figure(figsize=(16, 12))
    ax1 = plt.subplot(2, 2, 1)
    ax1.hist(effs, bins=20, color='#1f77b4', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Track-level Efficiency')
    ax1.set_title(f'Efficiency\nMean: {mean_eff*100:.2f}±{mean_eff_err*100:.2f}%')
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(purs, bins=20, color='#ff7f0e', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Track-level Purity')
    ax2.set_title(f'Purity\nMean: {mean_pur*100:.2f}±{mean_pur_err*100:.2f}%')
    ax2.grid(alpha=0.3)

    ax3 = plt.subplot(2, 2, 3)
    ax3.hist(n_preds, bins=np.arange(0, 10)-0.5, color='#2ca02c', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('# Predicted Tracks')
    ax3.set_ylabel('Events')
    ax3.grid(alpha=0.3)

    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    info = (
        f"Multi-Track Summary\n\n"
        f"Total events: {len(all_metrics)}\n"
        f"Avg predicted tracks: {np.mean(n_preds):.1f}\n"
        f"Avg true tracks: {np.mean(n_trues):.1f}\n"
        f"Mean track efficiency: {mean_eff*100:.3f}±{mean_eff_err*100:.3f}%\n"
        f"Mean track purity: {mean_pur*100:.3f}±{mean_pur_err*100:.3f}%\n"
        f"Overall Hit Efficiency: {overall_hit_eff*100:.3f}±{oh_eff_err*100:.3f}%\n"
        f"Overall Hit Purity: {overall_hit_pur*100:.3f}±{oh_pur_err*100:.3f}%\n"
        f"Overall Track Efficiency: {overall_track_eff*100:.3f}±{oh_track_err*100:.3f}%\n"
        f"Overall Clone/Fake Rate: {overall_fake_rate*100:.3f}±{oh_fake_err*100:.3f}%"
    )
    ax4.text(0.1, 0.5, info, fontsize=14, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    dist_pdf.savefig(fig)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', default='output_multi_track.pdf')
    parser.add_argument('--max-files', type=int, default=2)
    parser.add_argument('--data', type=bool, default=False, help='is data or MC (default: False)')
    parser.add_argument('--nproc', type=int, default=0, help='number of processes (0 = auto)')
    args = parser.parse_args()

    files = args.input[:args.max_files]
    nproc = args.nproc if args.nproc > 0 else cpu_count()

    temp_dir = tempfile.mkdtemp(prefix='track_pdf_')
    temp_files = []

    with Pool(processes=nproc) as pool:
        results = []
        for i, f in enumerate(files):
            print(f'Processing file {i+1}/{len(files)}: {f}')
            temp_pdf = os.path.join(temp_dir, f'temp_{i}.pdf')
            temp_files.append(temp_pdf)
            results.append(pool.apply_async(process_file_and_plot, (f, temp_pdf, args.data)))

        all_metrics = []
        for r in results:
            m = r.get()
            if m is not None:
                all_metrics.append(m)

    if temp_files:
        merger = PyPDF2.PdfMerger()
        for tf in temp_files:
            if os.path.exists(tf):
                merger.append(tf)
        merger.write(args.output)
        merger.close()

    shutil.rmtree(temp_dir)

    summary_file = os.path.splitext(args.output)[0] + '_summary.pdf'
    with PdfPages(summary_file) as dist_pdf:
        plot_summary(all_metrics, dist_pdf)

    print(f'\nDone: {args.output}')
    print(f'Summary: {summary_file}')


if __name__ == '__main__':
    main()