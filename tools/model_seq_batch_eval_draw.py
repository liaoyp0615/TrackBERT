import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
import os


distinct_colors = [
'#FF0000', '#FFA500', '#FFFF00', '#008000', '#00FFFF',
'#0000FF', '#800080', '#FFC0CB', '#000000', '#A52A2A'
]


def process_file_and_plot(file_path, pdf, is_data=False):
    column_names = [
        'trackIndex', 'layer', 'wire', 'localLayer', 'sLayer',
        'rawDriftDist', 'rawDriftDistErr', 'middleX', 'middleY'
    ]

    try:
        from io import StringIO
        # ========== 【修改1】提取 decay_length 和 is_barrel 元数据并过滤 ==========
        decay_length = None
        is_barrel = None
        lines = []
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
                    lines.append(line)

        df = pd.read_csv(
            StringIO(''.join(lines)),
            sep=r'\s+|,',
            header=None,
            names=column_names,
            engine='python'
        )
    except Exception as e:
        print(f"Read failed {file_path}: {e}")
        return None


    # ===================== 正确查找所有 SEP 行 =====================
    sep_rows = df[
        (df['trackIndex'] == 999.0) &
        (df['layer'] == 999.0) &
        (df['wire'] == 999.0)
    ].index.tolist()
    has_sep = len(sep_rows) > 0
    noise = pd.DataFrame()
    track_list = []

    # ===================== 【修复1】严格按 SEP 分割 =====================
    if has_sep:
        parts = []
        prev = 0
        for s in sep_rows:
            parts.append((prev, s))
            prev = s + 1
        parts.append((prev, len(df)))

        # 第一部分是 noise
        if parts[0][0] < parts[0][1]:
            noise = df.iloc[parts[0][0]:parts[0][1]]
            noise = noise.drop_duplicates(subset=['layer', 'wire'])

        # 后续都是 track
        for s, e in parts[1:]:
            if s >= e:
                continue
            seg = df.iloc[s:e]
            seg = seg[seg['trackIndex'] != 999.0]  # 过滤SEP
            seg = seg.drop_duplicates(subset=['layer', 'wire'])
            if len(seg) > 0:
                track_list.append(seg)
    else:
        # 纯Noise：全部数据作为noise
        noise = df.copy()
        noise = noise.drop_duplicates(subset=['layer', 'wire'])


    # ===================== 【修复2】提取所有真实 Track =====================
    true_unique = df.drop_duplicates(subset=['layer', 'wire'])
    true_track_ids = sorted([t for t in true_unique['trackIndex'].unique() if t >= 1 and t != 999.0])
    true_tracks = []
    for tid in true_track_ids:
        t = true_unique[true_unique['trackIndex'] == tid]
        if len(t) >= 3:
            true_tracks.append(t)


    # ===================== 【修复3】多对多最优匹配 =====================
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

            # 标准物理匹配条件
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
            'pred_idx': p_idx,
            'eff': best_eff,
            'eff_err': best_eff_err,
            'pur': best_pur,
            'pur_err': best_pur_err,
            'matched': best_match,
            'matched_true_df': true_tracks[best_true_idx] if best_match else None
        })


    # ===================== 绘图 =====================
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Circle((0, 0), 0.81, fill=False, color='black', alpha=0.5))
    ax.add_patch(Circle((0, 0), 0.06, fill=False, color='black', alpha=0.5))

    # ===================== 【核心修复】空noise安全绘图 =====================
    if not noise.empty:
        ax.scatter(noise['middleX']/100, noise['middleY']/100,
                   color='gray', marker='.', s=25, alpha=0.7, label=f'noise ({len(noise)})')
    else:
        print(f" -> Empty noise: {os.path.basename(file_path)}")

    # 绘制预测Track：区分正确/错误/未预测三类
    for i, t in enumerate(track_list):
        color = distinct_colors[i % len(distinct_colors)]
        tm = track_metrics[i] if i < len(track_metrics) else None

        if tm and tm['matched'] and tm['matched_true_df'] is not None:
            true_t = tm['matched_true_df']

            # 1. 预测正确：同时出现在预测和匹配真实 track 中
            correct = t.merge(true_t[['layer', 'wire']], on=['layer', 'wire'], how='inner')
            # 2. 预测错误：预测了但不在匹配的真实 track 里
            merged_l = t.merge(true_t[['layer', 'wire']], on=['layer', 'wire'], how='left', indicator=True)
            wrong = merged_l[merged_l['_merge'] == 'left_only'].drop(columns=['_merge'])
            # 3. 未预测：真实 track 有但预测中没有
            merged_r = true_t.merge(t[['layer', 'wire']], on=['layer', 'wire'], how='left', indicator=True)
            missed = merged_r[merged_r['_merge'] == 'left_only'].drop(columns=['_merge'])

            if not correct.empty:
                # 灰色底层实心圆
                ax.scatter(correct['middleX']/100, correct['middleY']/100,
                           color=color, marker='.', s=20)
                # 外层彩色空心圆环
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
            # 未匹配到任何真实 track，所有点视为预测错误
            ax.scatter(t['middleX']/100, t['middleY']/100,
                       color=color, marker='x', s=25, linewidths=1.2,
                       label=f'T{i+1} unmatched ({len(t)})')

    ax.set_xlim(-0.81, 0.81)
    ax.set_ylim(-0.81, 0.81)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    # ========== 【修改2】标题增加 is_barrel 标记 ==========
    title_str = f'File: {os.path.basename(file_path)}'
    if is_barrel is not None:
        title_str += f' | is_barrel: {is_barrel}'
    ax.set_title(title_str, fontsize=10)
    ax.legend(fontsize=7, loc='upper right')

    # 显示每个 Track 的效率和纯度
    if (has_sep or is_data) and track_metrics:
        text_lines = []
        # 可选：在信息框里补充 decay_length 和 is_barrel
        if decay_length is not None:
            text_lines.append(f'decay_length: {decay_length:.2f}')
        if is_barrel is not None:
            text_lines.append(f'is_barrel: {is_barrel}')

        for i, tm in enumerate(track_metrics):
            eps = tm['eff'] * 100
            eps_err = tm['eff_err'] * 100
            pur = tm['pur'] * 100
            pur_err = tm['pur_err'] * 100
            text_lines.append(f'Track {i+1}: $\\varepsilon={eps:.2f}\\pm{eps_err:.2f}$%, $p={pur:.2f}\\pm{pur_err:.2f}$%')
        full_text = '\n'.join(text_lines)
        ax.text(-0.77, 0.78, full_text, fontsize=8, weight='bold', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.4))

    pdf.savefig(fig)
    plt.close()

    if has_sep or is_data:
        # ========== 【修改3】返回结果增加元数据字段 ==========
        return {
            'filename': os.path.basename(file_path),
            'is_barrel': is_barrel,
            'decay_length': decay_length,
            'n_pred': len(track_list),
            'n_true': len(true_tracks),
            'metrics': track_metrics
        }
    else:
        print(f" -> Pure noise: {os.path.basename(file_path)}")
        return None



def plot_summary(all_metrics, dist_pdf):
    if not all_metrics:
        return

    effs = []
    purs = []
    n_preds = []
    n_trues = []

    for m in all_metrics:
        n_preds.append(m['n_pred'])
        n_trues.append(m['n_true'])
        for tm in m['metrics']:
            effs.append(tm['eff'])
            purs.append(tm['pur'])

    fig = plt.figure(figsize=(16, 12))

    ax1 = plt.subplot(2, 2, 1)
    ax1.hist(effs, bins=20, color='#1f77b4', alpha=0.7, edgecolor='black')
    mean_eff = np.mean(effs)
    mean_eff_err = np.sqrt(mean_eff * (1 - mean_eff) / len(effs)) if len(effs) > 0 else 0
    ax1.set_xlabel('Track-level Efficiency')
    ax1.set_title(f'Efficiency\nMean: {mean_eff*100:.2f}%, StdErr: {mean_eff_err*100:.2f}%')
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(purs, bins=20, color='#ff7f0e', alpha=0.7, edgecolor='black')
    mean_pur = np.mean(purs)
    mean_pur_err = np.sqrt(mean_pur * (1 - mean_pur) / len(purs)) if len(purs) > 0 else 0
    ax2.set_title(f'Purity\nMean: {mean_pur*100:.2f}%, StdErr: {mean_pur_err*100:.2f}%')
    ax2.set_xlabel('Track-level Purity')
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
        f"Mean efficiency: {mean_eff*100:.3f}% ± {mean_eff_err*100:.3f}%\n"
        f"Mean purity: {mean_pur*100:.3f}% ± {mean_pur_err*100:.3f}%"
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
    args = parser.parse_args()

    is_data = args.data
    all_metrics = []
    with PdfPages(args.output) as pdf:
        for f in args.input[:args.max_files]:
            print(f'Processing: {f}')
            m = process_file_and_plot(f, pdf, is_data)
            if m:
                all_metrics.append(m)

    dist_file = os.path.splitext(args.output)[0] + '_summary.pdf'
    with PdfPages(dist_file) as dist_pdf:
        plot_summary(all_metrics, dist_pdf)

    print(f'\nDone: {args.output}')
    print(f'Summary: {dist_file}')


if __name__ == '__main__':
    main()
