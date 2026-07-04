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

def read_track_params(file_path):
    """从文件末尾读取 TRACK_PARAMS 块。返回 {trackIndex: [dr, phi0, kappa, dz, tanl]}"""
    params = {}
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
        in_block = False
        for line in lines:
            line = line.strip()
            if line == "TRACK_PARAMS":
                in_block = True
                continue
            if in_block:
                vals = line.split(',')
                if len(vals) != 6:
                    break
                params[int(vals[0])] = [float(x) for x in vals[1:]]
    except Exception:
        pass
    return params


def format_param_line(name, pred_val, true_val=None):
    """格式化单个参数的 pred vs true 显示字符串"""
    if true_val is not None:
        return f"{name}: {pred_val:.4f} (true: {true_val:.4f})"
    return f"{name}: {pred_val:.4f}"


def process_file_and_plot(file_path, pdf, is_data=False):
    column_names = [
        'trackIndex', 'layer', 'wire', 'localLayer', 'sLayer',
        'rawDriftDist', 'rawDriftDistErr', 'middleX', 'middleY'
    ]

    # 读取对应的 true 文件（如果存在）
    true_path = file_path.replace('_pred.txt', '_true.txt')
    params_pred = read_track_params(file_path)
    params_true = read_track_params(true_path)

    try:
        from io import StringIO
        with open(file_path, 'r') as fh:
            raw_lines = fh.readlines()

        # 过滤掉 decay_length 和 TRACK_PARAMS 相关行
        hit_lines = []
        in_params = False
        for l in raw_lines:
            stripped = l.strip()
            if stripped.startswith('decay_length:'):
                continue
            if stripped == 'TRACK_PARAMS':
                in_params = True
                continue
            if in_params:
                continue
            hit_lines.append(l)

        df = pd.read_csv(
            StringIO(''.join(hit_lines)),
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
    # has_sep = False # TEST: draw for data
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
        best_pur = 0.0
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
                best_eff = eff
                best_match = True

        if best_match:
            used_true_indices.add(best_true_idx)

        track_metrics.append({
            'pred_idx': p_idx,
            'eff': best_eff,
            'pur': best_pur,
            'matched': best_match,
            'matched_true_df': true_tracks[best_true_idx] if best_match else None,
            'matched_true_id': true_track_ids[best_true_idx] if best_match else -1
        })

    # 收集 matched track 的预测参数和真实参数，用于统计
    param_pairs = []  # [(pred_vals, true_vals, filename, track_label)]
    for tm in track_metrics:
        if tm['matched'] and tm['matched_true_id'] > 0:
            true_tid = tm['matched_true_id']
            if true_tid in params_true and tm['pred_idx'] + 1 in params_pred:
                param_pairs.append({
                    'pred': params_pred[tm['pred_idx'] + 1],
                    'true': params_true[true_tid],
                    'file': os.path.basename(file_path),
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
    ax.set_title(f'File: {os.path.basename(file_path)}', fontsize=10)
    ax.legend(fontsize=7, loc='upper right')

    # 显示每个 Track 的效率和纯度
    if (has_sep or is_data) and track_metrics:
        text_lines = []
        for i, tm in enumerate(track_metrics):
            eps = tm['eff'] * 100
            pur = tm['pur'] * 100
            text_lines.append(f'Track {i+1}: $\\varepsilon={eps:.1f}$%, $p={pur:.1f}$%')
        full_text = '\n'.join(text_lines)
        ax.text(-0.77, 0.78, full_text, fontsize=8, weight='bold', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.4))

    # 显示预测的 Track Parameters（trackIndex >= 1）
    if params_pred:
        param_lines = []
        param_names = ['dr', 'phi0', 'kappa', 'dz', 'tanl']
        for tk_idx in sorted(params_pred.keys()):
            if tk_idx == 0:
                continue
            p = params_pred[tk_idx]
            t = params_true.get(tk_idx)
            for name, pv, tv in zip(param_names, p, (t or [None]*5)):
                param_lines.append(format_param_line(name, pv, tv))
        if param_lines:
            param_text = 'Pred vs True:\n' + '\n'.join(param_lines)
            ax.text(0.40, -0.55, param_text, fontsize=6.5, va='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

    pdf.savefig(fig)
    plt.close()

    if has_sep or is_data:
        return {
            'filename': os.path.basename(file_path),
            'n_pred': len(track_list),
            'n_true': len(true_tracks),
            'metrics': track_metrics,
            'param_pairs': param_pairs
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
    ax1.set_xlabel('Track-level Efficiency')
    ax1.set_title(f'Efficiency\nMean: {np.mean(effs):.2f}')
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(purs, bins=20, color='#ff7f0e', alpha=0.7, edgecolor='black')
    ax2.set_title(f'Purity\nMean: {np.mean(purs):.2f}')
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
        f"Mean efficiency: {np.mean(effs)*100:.1f}%\n"
        f"Mean purity: {np.mean(purs)*100:.1f}%"
    )
    ax4.text(0.1, 0.5, info, fontsize=14, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    dist_pdf.savefig(fig)
    plt.close()


def plot_param_summary(all_metrics, param_pdf):
    """Track参数统计分布：pred vs true 双直方图 + 残差分布"""
    param_names = ['dr', 'phi0', 'kappa', 'dz', 'tanl']
    n_params = len(param_names)

    # 收集所有匹配track的参数对
    all_preds = [[] for _ in range(n_params)]
    all_trues = [[] for _ in range(n_params)]
    residuals = [[] for _ in range(n_params)]

    for m in all_metrics:
        for pp in m.get('param_pairs', []):
            for i in range(n_params):
                if abs(pp['true'][i] + 1) > 1e-6:  # true != -1 (noise placeholder)
                    all_preds[i].append(pp['pred'][i])
                    all_trues[i].append(pp['true'][i])
                    residuals[i].append(pp['pred'][i] - pp['true'][i])

    for i in range(n_params):
        if len(all_preds[i]) == 0:
            continue
        pred_arr = np.array(all_preds[i])
        true_arr = np.array(all_trues[i])
        res_arr = np.array(residuals[i])

        fig = plt.figure(figsize=(16, 10))

        # 左: pred vs true 双直方图
        ax1 = plt.subplot(2, 3, 1)
        ax1.hist(pred_arr, bins=30, color='#1f77b4', alpha=0.6, label=f'Pred (N={len(pred_arr)})')
        ax1.hist(true_arr, bins=30, color='#ff7f0e', alpha=0.6, label=f'True (N={len(true_arr)})')
        ax1.set_xlabel(param_names[i])
        ax1.set_ylabel('Counts')
        ax1.set_title(f'{param_names[i]}: Pred vs True')
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.3)

        # 右: 残差分布
        ax2 = plt.subplot(2, 3, 2)
        ax2.hist(res_arr, bins=30, color='#2ca02c', alpha=0.7, edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=1)
        ax2.set_xlabel(f'{param_names[i]} residual (pred - true)')
        ax2.set_ylabel('Counts')
        ax2.set_title(f'{param_names[i]} Residual\nMean={res_arr.mean():.4f}, Std={res_arr.std():.4f}, '
                      f'MAE={np.abs(res_arr).mean():.4f}')
        ax2.grid(alpha=0.3)

        # 右下: scatter pred vs true
        ax3 = plt.subplot(2, 3, 3)
        ax3.scatter(true_arr, pred_arr, c='#9467bd', alpha=0.5, s=10)
        mn = min(true_arr.min(), pred_arr.min())
        mx = max(true_arr.max(), pred_arr.max())
        ax3.plot([mn, mx], [mn, mx], 'r--', linewidth=1)
        ax3.set_xlabel(f'True {param_names[i]}')
        ax3.set_ylabel(f'Pred {param_names[i]}')
        ax3.set_title(f'{param_names[i]}: Pred vs True')

        # 残差 vs true 散点图
        ax4 = plt.subplot(2, 3, 4)
        ax4.scatter(true_arr, res_arr, c='#d62728', alpha=0.5, s=10)
        ax4.axhline(0, color='black', linestyle='--', linewidth=1)
        ax4.set_xlabel(f'True {param_names[i]}')
        ax4.set_ylabel(f'Residual')
        ax4.set_title(f'{param_names[i]}: Residual vs True')
        ax4.grid(alpha=0.3)

        # Pull 分布 (residual / std)
        ax5 = plt.subplot(2, 3, 5)
        std = res_arr.std()
        if std > 1e-8:
            pulls = res_arr / std
            ax5.hist(pulls, bins=30, color='#1f77b4', alpha=0.7, edgecolor='black')
            ax5.axvline(0, color='red', linestyle='--', linewidth=1)
            ax5.set_xlabel(f'Pull ({param_names[i]})')
            ax5.set_ylabel('Counts')
            ax5.set_title(f'{param_names[i]} Pull\nMean={pulls.mean():.3f}, Std={pulls.std():.3f}')
            ax5.grid(alpha=0.3)

        # 统计文字
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        stats = (
            f"{param_names[i]} Statistics\n\n"
            f"N = {len(pred_arr)}\n\n"
            f"Pred: mean={pred_arr.mean():.4f} +/- {pred_arr.std():.4f}\n"
            f"True: mean={true_arr.mean():.4f} +/- {true_arr.std():.4f}\n"
            f"MAE = {np.abs(res_arr).mean():.4f}\n"
            f"RMSE = {np.sqrt((res_arr**2).mean()):.4f}\n"
            f"Bias = {res_arr.mean():.4f}\n"
            f"Corr = {np.corrcoef(pred_arr, true_arr)[0,1]:.4f}"
        )
        ax6.text(0.1, 0.5, stats, fontsize=12, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        plt.tight_layout()
        param_pdf.savefig(fig)
        plt.close()


def plot_all_summary(all_metrics, dist_pdf):
    """Efficiency/Purity 分布（原 plot_summary）"""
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
    ax1.set_xlabel('Track-level Efficiency')
    ax1.set_title(f'Efficiency\nMean: {np.mean(effs):.2f}')
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(purs, bins=20, color='#ff7f0e', alpha=0.7, edgecolor='black')
    ax2.set_title(f'Purity\nMean: {np.mean(purs):.2f}')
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
        f"Mean efficiency: {np.mean(effs)*100:.1f}%\n"
        f"Mean purity: {np.mean(purs)*100:.1f}%"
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
        plot_all_summary(all_metrics, dist_pdf)

    param_file = os.path.splitext(args.output)[0] + '_trkPar.pdf'
    with PdfPages(param_file) as param_pdf:
        plot_param_summary(all_metrics, param_pdf)

    print(f'\nDone: {args.output}')
    print(f'Summary: {dist_file}')
    print(f'Track Params: {param_file}')

if __name__ == '__main__':
    main()