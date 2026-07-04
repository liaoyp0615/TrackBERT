import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ===================== 工具函数 =====================
def binomial_err(eff, n):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(eff * (1 - eff) / n) if (n > 0 and not np.isnan(eff)) else np.nan

def merge_traditional_by_error_weight(decay_lengths, efficiencies, errors, bin_width=2.0):
    """
    按误差权重合并传统方法数据到指定bin宽
    权重定义为: w_i = 1 / σ_i^2

    返回: (centers, effs, errs, widths)
    合并误差同时计算基于加权和的等效样本数并用二项误差进行约束，最终误差取二者之一（若可用）
    """
    decay_lengths = np.array(decay_lengths)
    efficiencies = np.array(efficiencies)
    errors = np.array(errors)

    # 定义bin边界
    min_decay = np.floor(decay_lengths.min())
    max_decay = np.ceil(decay_lengths.max())
    bin_edges = np.arange(min_decay, max_decay + bin_width, bin_width)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    merged_centers = []
    merged_evt_effs = []
    merged_evt_errs = []
    merged_trk_effs = []
    merged_trk_errs = []
    merged_widths = []

    # 对每个bin进行加权平均
    for i in range(len(bin_edges) - 1):
        mask = (decay_lengths >= bin_edges[i]) & (decay_lengths < bin_edges[i+1])

        if np.sum(mask) == 0:
            continue

        # 获取该bin内的数据
        bin_effs = efficiencies[mask]
        bin_errs = errors[mask]

        # 计算权重（排除误差为0的点）
        with np.errstate(divide='ignore', invalid='ignore'):
            weights = np.where(bin_errs > 0, 1.0 / (bin_errs ** 2), 0.0)

        if np.sum(weights) == 0:
            # 如果没有有效的权重，使用简单平均
            merged_eff = np.mean(bin_effs)
            # 采用样本标准误作为保守估计
            merged_err = np.std(bin_effs) / np.sqrt(len(bin_effs))
        else:
            # 加权平均
            sum_w = np.sum(weights)
            merged_eff = np.sum(weights * bin_effs) / sum_w
            # 物理约束：效率必须在[0,1]
            merged_eff = np.clip(merged_eff, 0.0, 1.0)

            # 合并误差：来自权重的统计误差（独立样本时的最小方差）
            merged_err_stat = 1.0 / np.sqrt(sum_w)

            # 估计等效样本数 N_eff = (Σw)^2 / Σ(w^2)
            sum_w2 = np.sum(weights ** 2)
            if sum_w2 > 0:
                N_eff = (sum_w ** 2) / sum_w2
            else:
                N_eff = 0.0

            # 计算加权χ²以评估样本间一致性：χ² = Σ w_i * (x_i - μ)^2
            chi2 = np.sum(weights * (bin_effs - merged_eff) ** 2)
            dof = max(1, np.sum(mask) - 1)
            reduced_chi2 = chi2 / dof if dof > 0 else 1.0

            # 若 reduced_chi2 <= 1，认为数据与声明误差一致，使用 merged_err_stat
            # 若 reduced_chi2 > 1，按 sqrt(reduced_chi2) 放大误差（标准做法）
            scale = np.sqrt(reduced_chi2) if reduced_chi2 > 1.0 else 1.0
            merged_err = merged_err_stat * scale

            # 另外计算基于二项分布的误差作为比较（若 N_eff 有意义）
            if N_eff > 0:
                merged_err_binom = np.sqrt(merged_eff * (1.0 - merged_eff) / N_eff)
                # 在极端情况下选取更保守的误差
                if merged_err_binom > merged_err:
                    merged_err = merged_err_binom

        # 将效率开根号得到track级别效率和误差
        merged_trk_eff = np.sqrt(merged_eff)
        merged_trk_err = 0.5 * merged_err / merged_eff if merged_eff > 0 else np.nan

        merged_centers.append(bin_centers[i])
        merged_evt_effs.append(merged_eff)
        merged_evt_errs.append(merged_err)
        merged_trk_effs.append(merged_trk_eff)
        merged_trk_errs.append(merged_trk_err)
        merged_widths.append(bin_edges[i+1] - bin_edges[i])

    return np.array(merged_centers), np.array(merged_evt_effs), np.array(merged_evt_errs), np.array(merged_trk_effs), np.array(merged_trk_errs), np.array(merged_widths)

def ratio_err(a, a_err, b, b_err):
    a = np.array(a)
    a_err = np.array(a_err)
    b = np.array(b)
    b_err = np.array(b_err)
    
    f = np.full_like(a, np.nan)
    fe = np.full_like(a, np.nan)
    mask = (b > 0) & (a > 0) & (a_err >= 0) & (b_err >= 0)
    if np.any(mask):
        f[mask] = a[mask] / b[mask]
        fe[mask] = f[mask] * np.sqrt((a_err[mask]/a[mask])**2 + (b_err[mask]/b[mask])**2)
    return f, fe

def merge_bins_with_edges(centers, N, values_dict, min_count=10):
    centers = np.array(centers, dtype=float)
    N = np.array(N, dtype=int)
    valid_mask = N > 0
    centers = centers[valid_mask]
    N = N[valid_mask]

    for k in values_dict:
        values_dict[k] = np.array(values_dict[k])[valid_mask]

    c_list = centers.tolist()
    n_list = N.tolist()
    val_lists = {k: values_dict[k].tolist() for k in values_dict}

    i = len(c_list) - 1
    while i > 0:
        if n_list[i] < min_count:
            w_prev = n_list[i-1]
            w_curr = n_list[i]

            n_list[i-1] += n_list[i]
            c_list[i-1] = (c_list[i-1] * w_prev + c_list[i] * w_curr) / (w_prev + w_curr)

            for k in val_lists:
                v_prev = val_lists[k][i-1]
                v_curr = val_lists[k][i]
                val_lists[k][i-1] = (v_prev * w_prev + v_curr * w_curr) / (w_prev + w_curr)

            del c_list[i]
            del n_list[i]
            for k in val_lists:
                del val_lists[k][i]
            i -= 1
        i -= 1

    c_arr = np.array(c_list)
    n_arr = np.array(n_list)
    val_arrs = {k: np.array(val_lists[k]) for k in val_lists}

    edges = [c_arr[0] - (c_arr[1] - c_arr[0])/2]
    for i in range(len(c_arr)-1):
        edges.append((c_arr[i] + c_arr[i+1])/2)
    edges.append(c_arr[-1] + (c_arr[-1] - c_arr[-2])/2)
    edges = np.array(edges)
    widths = edges[1:] - edges[:-1]

    return c_arr, n_arr, edges, widths, val_arrs

# ===================== 主绘图函数 =====================
def plot_final_merged_non_uniform(
    centers, N,
    pred_trk_eff, true_trk_eff,
    pred_trk_pur, true_trk_pur,
    pred_evt_eff, true_evt_eff,
    traditional_decay_lengths=None, 
    traditional_evt_eff=None, traditional_evt_err=None,
    traditional_trk_eff=None, traditional_trk_err=None,
    traditional_widths=None,
    min_merge_count=10, 
    use_percentage=False,
    output_pdf="Ks_Final_NonUniform.pdf"
):
    val_dict = {
        'pte': pred_trk_eff,
        'tte': true_trk_eff,
        'ptp': pred_trk_pur,
        'ttp': true_trk_pur,
        'pee': pred_evt_eff,
        'tee': true_evt_eff
    }

    m_c, m_N, m_edges, m_widths, m_vals = merge_bins_with_edges(
        centers, N, val_dict, min_merge_count
    )

    m_pte = m_vals['pte']
    m_tte = m_vals['tte']
    m_ptp = m_vals['ptp']
    m_ttp = m_vals['ttp']
    m_pee = m_vals['pee']
    m_tee = m_vals['tee']

    m_pte_err = np.array([binomial_err(v, n) for v, n in zip(m_pte, m_N)])
    m_tte_err = np.array([binomial_err(v, n) for v, n in zip(m_tte, m_N)])
    m_ptp_err = np.array([binomial_err(v, n) for v, n in zip(m_ptp, m_N)])
    m_ttp_err = np.array([binomial_err(v, n) for v, n in zip(m_ttp, m_N)])
    m_pee_err = np.array([binomial_err(v, n) for v, n in zip(m_pee, m_N)])
    m_tee_err = np.array([binomial_err(v, n) for v, n in zip(m_tee, m_N)])

    eff_ratio, eff_err = ratio_err(m_pte, m_pte_err, m_tte, m_tte_err)
    pur_ratio, pur_err = ratio_err(m_ptp, m_ptp_err, m_ttp, m_ttp_err)
    evt_ratio, evt_err = ratio_err(m_pee, m_pee_err, m_tee, m_tee_err)


    if use_percentage:
        eff_ratio *= 100
        eff_err *= 100
        pur_ratio *= 100
        pur_err *= 100
        evt_ratio *= 100
        evt_err *= 100

        traditional_evt_eff *= 100
        traditional_evt_err *= 100
        traditional_trk_eff *= 100
        traditional_trk_err *= 100



    plt.rcParams.update({'font.size': 12})
    fig, axes = plt.subplots(3, 1, figsize=(10, 13))
    # fig.suptitle('Track/Event Reconstruction (pred / truth) | Non-uniform bins', fontsize=15)

    ax = axes[0]
    v_eff = ~np.isnan(eff_ratio)
    v_pur = ~np.isnan(pur_ratio)
    ax.errorbar(m_c[v_eff], eff_ratio[v_eff],
                xerr=m_widths[v_eff]/2, yerr=eff_err[v_eff],
                fmt='o-', color="#e44b3a", lw=2, capsize=4, label='Track Efficiency Ratio')
    ax.errorbar(m_c[v_pur], pur_ratio[v_pur],
                xerr=m_widths[v_pur]/2, yerr=pur_err[v_pur],
                fmt='s--', color="#3667C1", lw=2, capsize=4, label='Track Purity Ratio')
    if use_percentage:
        ax.axhline(100, color='black', linestyle='--', alpha=0.6, label='Ideal')
    else:
        ax.axhline(1, color='black', linestyle='--', alpha=0.6, label='Ideal')
    ax.set_ylabel('pred / truth')
    ax.set_ylim(0,1.05)
    if use_percentage:
        ax.set_ylabel('pred / truth (%)')
        ax.set_ylim(0,105)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    ax = axes[1]
    v_evt = ~np.isnan(evt_ratio)
    ax.errorbar(m_c[v_evt], evt_ratio[v_evt],
                xerr=m_widths[v_evt]/2, yerr=evt_err[v_evt],
                fmt='D-', color="#7e709b", lw=2, capsize=4, label='Event Efficiency Ratio')
    if use_percentage:
        ax.axhline(100, color='black', linestyle='--', alpha=0.6)
    else:
        ax.axhline(1, color='black', linestyle='--', alpha=0.6)
    ax.set_ylabel('pred / truth')
    ax.set_ylim(0,1.05)
    if use_percentage:
        ax.set_ylabel('pred / truth (%)')
        ax.set_ylim(0,105)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.bar(m_c, m_N, width=m_widths, color="#77a8cc", alpha=0.75, edgecolor='black', align='center')
    ax.set_xlabel('Decay Length (cm)')
    ax.set_ylabel('Number of Events')
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    with PdfPages(output_pdf) as f:
        f.savefig(fig)
    plt.close()

    print("\n" + "="*140)
    print(f"{'Bin range':<12} {'N':<5} {'TrkEffRatio':<12} {'TrkPurRatio':<12} {'EvtEffRatio':<12}")
    print("-"*140)
    for i in range(len(m_c)):
        rng = f"{m_edges[i]:4.1f}-{m_edges[i+1]:4.1f}"
        if use_percentage:
            e = f"{eff_ratio[i]:.1f}%" if not np.isnan(eff_ratio[i]) else "--"
            p = f"{pur_ratio[i]:.1f}%" if not np.isnan(pur_ratio[i]) else "--"
            ev = f"{evt_ratio[i]:.1f}%" if not np.isnan(evt_ratio[i]) else "--"
        else:
            e = f"{eff_ratio[i]*100:.1f}%" if not np.isnan(eff_ratio[i]) else "--"
            p = f"{pur_ratio[i]*100:.1f}%" if not np.isnan(pur_ratio[i]) else "--"
            ev = f"{evt_ratio[i]*100:.1f}%" if not np.isnan(evt_ratio[i]) else "--"
        print(f"{rng:<12} {m_N[i]:<5d} {e:<11} {p:<11} {ev:<11}")
    print("="*140)
    print(f"✅ 输出文件: {output_pdf}")


    # 单独画Track级别的图
    plt.figure(figsize=(14, 8))

    if traditional_decay_lengths is not None and traditional_trk_eff is not None and traditional_trk_err is not None:
        xerr_vals = None
        if traditional_widths is not None:
            xerr_vals = traditional_widths / 2.0
        plt.errorbar(traditional_decay_lengths, traditional_trk_eff,
                     xerr=xerr_vals, yerr=traditional_trk_err,
                     fmt='s', color="#7e709b", lw=2, capsize=6, markersize=8, label='Traditional Method')

    v_eff = ~np.isnan(eff_ratio)
    v_pur = ~np.isnan(pur_ratio)
    plt.errorbar(m_c[v_eff], eff_ratio[v_eff],
                 xerr=m_widths[v_eff]/2, yerr=eff_err[v_eff],
                    fmt='o', color="#e44b3a", lw=2, capsize=6, markersize=8, label='This work (BERT)')
    if use_percentage:
        plt.axhline(100, color='black', linestyle='--', alpha=0.6, label='Ideal')
    else:
        plt.axhline(1, color='black', linestyle='--', alpha=0.6, label='Ideal')
    plt.xlabel('$K^0_S$ Decay Length (cm)', fontsize=20, fontweight='bold')
    plt.ylabel('$\\epsilon_{{track}}$', fontsize=20, fontweight='bold')
    plt.ylim(0.01,1.05)
    if use_percentage:
        plt.ylabel('$\\epsilon_{{track}}$ (%)', fontsize=20, fontweight='bold')
        plt.ylim(1.5,105)
    plt.xlim(0, 57)
    plt.legend(fontsize=14, frameon=True, edgecolor='black', framealpha=0.9)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    track_pdf = output_pdf.replace(".pdf", "_track.pdf")
    with PdfPages(track_pdf) as f:
        f.savefig(plt.gcf())
    plt.close()
    print(f"✅ 输出文件: {track_pdf}")


    #单独画Event级别的图（含传统方法对比）
    plt.figure(figsize=(14, 8))

    # 添加传统方法的效率（从用户提供的数据）
    if traditional_decay_lengths is not None and traditional_evt_eff is not None and traditional_evt_err is not None:
        xerr_vals = None
        if traditional_widths is not None:
            xerr_vals = traditional_widths / 2.0
        plt.errorbar(traditional_decay_lengths, traditional_evt_eff,
                     xerr=xerr_vals, yerr=traditional_evt_err,
                     fmt='s', color="#7e709b", lw=2, capsize=6, markersize=8, label='Traditional Method')

    v_evt = ~np.isnan(evt_ratio)
    plt.errorbar(m_c[v_evt], evt_ratio[v_evt],
                 xerr=m_widths[v_evt]/2, yerr=evt_err[v_evt],
                    fmt='o', color="#e44b3a", lw=2, capsize=6, markersize=8, label='This work (BERT)')
    
    if use_percentage:
        plt.axhline(100, color='black', linestyle='--', alpha=0.6, label='Ideal')
    else:
        plt.axhline(1, color='black', linestyle='--', alpha=0.6, label='Ideal')
    plt.xlabel('$K^0_S$ Decay Length (cm)', fontsize=20, fontweight='bold')
    plt.ylabel('$K^0_S$ Reconstruction Efficiency', fontsize=20, fontweight='bold')
    plt.ylim(0.01,1.05)
    if use_percentage:
        plt.ylabel('$K^0_S$ Reconstruction Efficiency (%)', fontsize=20, fontweight='bold')
        plt.ylim(0,105)
    plt.xlim(0, 57)
    plt.legend(fontsize=14, frameon=True, edgecolor='black', framealpha=0.9)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    event_pdf = output_pdf.replace(".pdf", "_event.pdf")
    with PdfPages(event_pdf) as f:
        f.savefig(plt.gcf())
    plt.close()
    print(f"✅ 输出文件: {event_pdf}")




# ===================== 你的数据 =====================
if __name__ == "__main__":
    centers = [2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62,66,70,74]
    
    # N = [1684,651,330,182,115,77,57,19,13,16,8,5,3,3,1,1,0,1,1]

    # pred_trk_eff = [0.887,0.891,0.875,0.869,0.876,0.842,0.839,0.901,0.688,0.893,0.660,0.848,0.500,0.416,0.327,1.000,np.nan,0.000,0.000]
    # pred_trk_pur = [0.881,0.889,0.870,0.862,0.873,0.836,0.844,0.891,0.662,0.845,0.498,0.759,0.256,0.376,0.500,0.533,np.nan,0.000,0.000]
    # pred_evt_eff = [0.876,0.900,0.891,0.901,0.913,0.909,0.877,0.947,0.692,1.000,0.625,1.000,0.333,0.333,0.000,1.000,np.nan,0.000,0.000]

    # true_trk_eff = [0.953,0.963,0.959,0.984,0.987,0.994,0.982,1.000,1.000,1.000,1.000,1.000,1.000,1.000,0.500,1.000,np.nan,0.000,1.000]
    # true_trk_pur = [0.953,0.963,0.959,0.984,0.987,0.994,0.982,1.000,1.000,1.000,1.000,1.000,1.000,1.000,0.500,1.000,np.nan,0.000,1.000]
    # true_evt_eff = [0.907,0.926,0.918,0.967,0.974,0.987,0.965,1.000,1.000,1.000,1.000,1.000,1.000,1.000,0.000,1.000,np.nan,0.000,1.000]

    N = [3820,1458,702,408,253,193,110,62,43,37,19,7,8,5,2,4,2,3,3]

    pred_trk_eff = [0.947,0.952,0.947,0.957,0.947,0.946,0.909,0.917,0.938,0.886,0.827,0.806,0.821,0.849,0.411,0.375,0.5,0.333,0.333]
    pred_trk_pur = [0.945,0.952,0.949,0.950,0.945,0.946,0.913,0.908,0.925,0.887,0.834,0.802,0.755,0.746,0.431,0.198,0.267,0.175,0.200]
    pred_evt_eff = [0.738,0.787,0.845,0.875,0.854,0.917,0.882,0.871,0.930,0.865,0.895,0.714,0.750,0.600,0.500,0.000,0.000,0.000,0.000]

    true_trk_eff = [0.949,0.957,0.973,0.975,0.978,0.984,0.977,0.984,1.000,0.986,1.000,1.000,1.000,1.000,1.000,0.750,1.000,0.333,0.667]
    true_trk_pur = [0.949,0.957,0.973,0.975,0.978,0.984,0.977,0.984,1.000,0.986,1.000,1.000,1.000,1.000,1.000,0.750,1.000,0.333,0.667]
    true_evt_eff = [0.773,0.816,0.865,0.887,0.885,0.943,0.918,0.968,0.977,0.946,1.000,0.857,1.000,1.000,1.000,0.750,1.000,0.333,0.667]

    # 传统方法的原始重建效率数据
    traditional_decay_lengths_raw = np.array([0.2, 0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0, 5.4, 5.8, 6.2, 6.6, 7.0, 7.4, 7.8, 8.2, 8.6, 9.0, 9.4, 9.8, 10.2, 10.6, 11.0, 11.4, 11.8, 12.2, 12.6, 13.0, 13.4, 13.8, 14.2, 14.6, 15.0, 15.4, 15.8, 16.2, 16.6, 17.0, 17.4, 17.8, 18.2, 18.6, 19.0, 19.4, 19.8, 20.2, 20.6, 21.0, 21.4, 21.8, 22.2, 22.6, 23.0, 23.4, 23.8, 24.2, 24.6, 25.0, 25.4, 25.8, 26.2, 26.6, 27.0, 27.4, 27.8, 28.2, 28.6, 29.0, 29.4, 29.8, 30.2, 30.6, 31.0, 31.4, 31.8, 32.2, 32.6, 33.0, 33.4, 33.8, 34.2, 34.6, 35.0, 35.4, 35.8, 36.2, 36.6, 37.0, 37.4, 37.8, 38.2, 38.6, 39.0, 39.4, 39.8])
    traditional_eff_raw = np.array([1.011952, 1.031250, 1.007853, 1.007895, 1.016181, 1.054140, 1.044828, 0.996390, 1.030405, 1.019685, 1.022642, 1.027397, 1.035088, 1.039648, 1.030928, 0.972222, 1.000000, 0.987654, 1.006289, 0.992366, 1.026144, 1.047170, 0.966942, 1.008772, 0.965517, 1.027027, 0.990741, 0.979798, 0.955056, 1.033708, 0.988235, 0.928571, 0.977778, 1.000000, 0.950000, 0.923077, 0.956522, 0.967742, 0.903226, 0.913043, 0.891304, 0.913043, 0.849057, 0.891892, 0.954545, 0.847826, 0.884615, 0.883721, 0.880000, 1.000000, 0.757576, 0.781250, 0.833333, 0.923077, 0.782609, 0.800000, 0.812500, 0.906250, 0.920000, 0.944444, 0.869565, 0.952381, 0.705882, 0.533333, 0.625000, 0.888889, 0.846154, 0.750000, 0.461538, 0.625000, 0.900000, 0.500000, 0.666667, 0.571429, 0.615385, 0.142857, 0.833333, 0.714286, 0.333333, 0.714286, 0.500000, 0.250000, 0.000000, 0.166667, 0.000000, 0.000000, 0.166667, 0.000000, 0.111111, 0.000000, 0.166667, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000])
    traditional_err_raw = np.array([0.071381, 0.042869, 0.039272, 0.037463, 0.044368, 0.038921, 0.039307, 0.041905, 0.038084, 0.031792, 0.033828, 0.039304, 0.034399, 0.031544, 0.034894, 0.043125, 0.034237, 0.034026, 0.036329, 0.047114, 0.040292, 0.047407, 0.045487, 0.040282, 0.036386, 0.043342, 0.038512, 0.038480, 0.046613, 0.033542, 0.048341, 0.050891, 0.033845, 0.069719, 0.068670, 0.043301, 0.055185, 0.052517, 0.047246, 0.046449, 0.069780, 0.049972, 0.072004, 0.069361, 0.066614, 0.064085, 0.123339, 0.078571, 0.093878, 0.134131, 0.091999, 0.092792, 0.086736, 0.086097, 0.123642, 0.136626, 0.119898, 0.075329, 0.089217, 0.090173, 0.100953, 0.146137, 0.110510, 0.128812, 0.141682, 0.207119, 0.133722, 0.139754, 0.163793, 0.200369, 0.189737, 0.144338, 0.136083, 0.187044, 0.149560, 0.132260, 0.284638, 0.248090, 0.157135, 0.170747, 0.195434, 0.153093, 0.000000, 0.152145, 0.000000, 0.000000, 0.161971, 0.000000, 0.106058, 0.000000, 0.159571, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000])
    
    # 按误差权重合并到2cm宽的bin（返回中心、效率、误差、宽度）
    traditional_decay_lengths, traditional_evt_eff, traditional_evt_err, traditional_trk_eff, traditional_trk_err, traditional_widths = merge_traditional_by_error_weight(
        traditional_decay_lengths_raw, traditional_eff_raw, traditional_err_raw, bin_width=2.0
    )
    
    print(f"传统方法数据合并信息:")
    print(f"原始数据点数: {len(traditional_decay_lengths_raw)}")
    print(f"合并后bin数: {len(traditional_decay_lengths)}")
    if len(traditional_decay_lengths) > 0:
        print(f"合并后decay length范围: {traditional_decay_lengths[0]:.2f}-{traditional_decay_lengths[-1]:.2f} cm")
    else:
        print("合并后没有有效bin")

    plot_final_merged_non_uniform(
        centers=centers, N=N,
        pred_trk_eff=pred_trk_eff, true_trk_eff=true_trk_eff,
        pred_trk_pur=pred_trk_pur, true_trk_pur=true_trk_pur,
        pred_evt_eff=pred_evt_eff, true_evt_eff=true_evt_eff,
        traditional_decay_lengths=traditional_decay_lengths,
        traditional_evt_eff=traditional_evt_eff,
        traditional_evt_err=traditional_evt_err,
        traditional_trk_eff=traditional_trk_eff,
        traditional_trk_err=traditional_trk_err,
        traditional_widths=traditional_widths,
        min_merge_count=20,
        use_percentage=True,
        output_pdf="Ks_eff_vs_decay_length.pdf"
    )