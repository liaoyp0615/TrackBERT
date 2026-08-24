import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def binomial_err(eff, n):
    """二项分布标准误差计算"""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(eff * (1 - eff) / n) if (n > 0 and not np.isnan(eff)) else np.nan


def draw_comparison(x_ml, y_ml, yerr_ml,
                    x_trad, y_trad, yerr_trad,
                    xlabel, ylabel, output_pdf,
                    bin_width=4.0, xlim=(0, 57), ylim=(2, 105)):
    """
    绘制 ML 与传统方法的效率对比误差棒图，完全保留原绘图风格
    """
    plt.figure(figsize=(14, 8))

    # x 方向误差（分箱半宽）
    xerr_ml = np.full_like(x_ml, bin_width / 2)
    xerr_trad = np.full_like(x_trad, bin_width / 2)

    # 绘制两组误差棒
    plt.errorbar(x_ml, y_ml,
                 xerr=xerr_ml, yerr=yerr_ml,
                 fmt='o', color="#e44b3a", lw=2, capsize=8, markersize=12,
                 label='This work (BERT)')
    plt.errorbar(x_trad, y_trad,
                 xerr=xerr_trad, yerr=yerr_trad,
                 fmt='s', color="#7e709b", lw=2, capsize=8, markersize=12,
                 label='Traditional Method')

    # 坐标轴与标签
    plt.xlabel(xlabel, fontsize=24, fontweight='bold')
    plt.ylabel(ylabel, fontsize=26, fontweight='bold')
    plt.xlim(xlim)
    plt.ylim(ylim)

    # 图例、刻度、网格
    plt.legend(fontsize=24, frameon=True, edgecolor='black', framealpha=0.9)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.grid(alpha=0.3)

    plt.tight_layout()
    with PdfPages(output_pdf) as f:
        f.savefig(plt.gcf())
    plt.close()
    print(f"✅ 输出文件: {output_pdf}")


if __name__ == "__main__":
    # ===================== 数据配置 =====================
    # ML 方法分箱中心与事例数
    decay_centers_ml = np.array([2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50])
    N = np.array([4376, 1298, 580, 316, 221, 138, 78, 43, 35, 16, 13, 4, 8])

    # ML 方法效率（0~1 小数形式）
    ml_track_eff = np.array([0.935, 0.947, 0.932, 0.924, 0.946, 0.932, 0.901, 0.901, 0.893,
                             0.775, 0.823, 0.938, 0.746])
    ml_event_eff = np.array([0.707, 0.830, 0.898, 0.905, 0.955, 0.957, 0.987, 0.884, 0.943,
                             0.625, 0.769, 0.500, 0.250])

    # ML 方法truth分母
    ml_track_eff_truth = np.array([0.943, 0.972, 0.986, 0.986, 0.995, 0.996, 1.000, 1.000, 1.000,
                                   1.000, 1.000, 1.000, 1.000])
    ml_event_eff_truth = np.array([0.753, 0.852, 0.934, 0.956, 0.986, 0.986, 1.000, 1.000, 1.000,
                                   1.000, 1.000, 1.000, 1.000])

    # 计算ML实际效率
    ml_track_eff = ml_track_eff / ml_track_eff_truth
    ml_event_eff = ml_event_eff / ml_event_eff_truth


    # 传统方法数据（0~1 小数形式）
    decay_centers_trad = np.array([2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 42.0, 46.0, 50.0])
    trad_track_eff = np.array([0.952462, 0.967942, 0.962215, 0.953815, 0.940559, 0.914201, 0.835000,
                               0.798507, 0.639535, 0.388889, 0.441176, 0.312500, 0.000000])
    trad_track_err = np.array([0.002778, 0.004006, 0.006135, 0.009405, 0.013981, 0.021544, 0.037118,
                               0.049004, 0.073220, 0.093819, 0.120426, 0.163876, 0.000000])
    trad_event_eff = trad_track_eff
    trad_event_err = trad_track_err

    # ===================== 误差计算 & 百分比转换 =====================
    ml_track_err = np.array([binomial_err(e, n) for e, n in zip(ml_track_eff, N)])
    ml_event_err = np.array([binomial_err(e, n) for e, n in zip(ml_event_eff, N)])

    # 统一转为百分比
    to_pct = lambda arr: arr * 100
    ml_track_eff_pct, ml_track_err_pct = to_pct(ml_track_eff), to_pct(ml_track_err)
    ml_event_eff_pct, ml_event_err_pct = to_pct(ml_event_eff), to_pct(ml_event_err)
    trad_track_eff_pct, trad_track_err_pct = to_pct(trad_track_eff), to_pct(trad_track_err)
    trad_event_eff_pct, trad_event_err_pct = to_pct(trad_event_eff), to_pct(trad_event_err)

    # ===================== 绘图输出 =====================
    # 1. 径迹级效率对比
    draw_comparison(
        decay_centers_ml, ml_track_eff_pct, ml_track_err_pct,
        decay_centers_trad, trad_track_eff_pct, trad_track_err_pct,
        xlabel=r'$\mathbf{K^0_S}$ Decay Length (cm)',
        ylabel=r'$\mathbf{\epsilon_{track}}$ (%)',
        output_pdf='Ks_performance.pdf'
    )

    # 2. 事例级效率对比
    draw_comparison(
        decay_centers_ml, ml_event_eff_pct, ml_event_err_pct,
        decay_centers_trad, trad_event_eff_pct, trad_event_err_pct,
        xlabel=r'$\mathbf{K^0_S}$ Decay Length (cm)',
        ylabel=r'$\mathbf{K^0_S}$ Reconstruction Efficiency (%)',
        output_pdf='Ks_performance_event.pdf'
    )

    # ===================== 终端打印数值 =====================
    print("\n" + "="*70)
    print(f"{'Decay Length (cm)':<20} {'ML Track Eff (%)':<18} {'Trad Track Eff (%)':<18}")
    print("-"*70)
    for i in range(len(decay_centers_trad)):
        print(f"{decay_centers_ml[i]:<20.0f} {ml_track_eff_pct[i]:<18.2f} {trad_track_eff_pct[i]:<18.2f}")
    print("="*70)
