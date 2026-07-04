import uproot
import matplotlib.pyplot as plt
import numpy as np

# ===================== 配置项 =====================
root_file_path = "hist.root"
save_path1 = "./eff.png"
save_path2 = "./ratio.png"
save_path_both = "./eff_ratio.png"
ratio_txt_path = "./ratio_data.txt"

# ===================== 读取ROOT直方图 =====================
with uproot.open(root_file_path) as f:
    boss_h3 = f["boss_eff"]
    ideal_h3 = f["ideal_eff"]

    x_boss = boss_h3.axis().centers()
    y_boss = boss_h3.values()
    ey_boss = boss_h3.errors()

    x_ideal = ideal_h3.axis().centers()
    y_ideal = ideal_h3.values()
    ey_ideal = ideal_h3.errors()

# ===================== 安全计算比值 + 误差 =====================
ratio = np.divide(y_boss, y_ideal, out=np.zeros_like(y_boss), where=y_ideal!=0)

mask = (y_boss > 0) & (y_ideal > 0)
ratio_error = np.zeros_like(ratio)
ratio_error[mask] = ratio[mask] * np.sqrt(
    (ey_boss[mask]/y_boss[mask])**2 +
    (ey_ideal[mask]/y_ideal[mask])**2
)

# ===================== 图1：效率分布图 =====================
plt.figure(figsize=(12, 8), dpi=100)
ax = plt.gca()

ax.errorbar(x_boss, y_boss, yerr=ey_boss, fmt='o', color='black', markersize=5, capsize=3, label='boss706a')
ax.errorbar(x_ideal, y_ideal, yerr=ey_ideal, fmt='o', color='red', markersize=5, capsize=3, label='IdealTracking')

ax.set_title("The distribution of Ks reconstruction efficiency with decay length", fontsize=14, pad=20)
ax.set_xlabel("Ks_decay [ cm ]", fontsize=16, labelpad=15)
ax.set_ylabel("eff", fontsize=16, labelpad=15)
ax.xaxis.set_label_coords(0.5, -0.12)
ax.yaxis.set_label_coords(-0.12, 0.5)
ax.tick_params(axis='x', labelsize=16, pad=8)
ax.tick_params(axis='y', labelsize=16, pad=8)
ax.set_ylim(0, 1.05)
plt.subplots_adjust(left=0.15, bottom=0.15)
ax.legend(loc='upper left', bbox_to_anchor=(0.2, 0.45), fontsize=14, frameon=True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.savefig(save_path1, bbox_inches='tight')
plt.close()

# ===================== 图2：比值图 =====================
plt.figure(figsize=(12, 8), dpi=100)
ax = plt.gca()

ax.errorbar(x_boss, ratio, yerr=ratio_error, fmt='o', color='blue', markersize=5, capsize=3, label='boss_eff / ideal_eff')
ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='ratio = 1.0')

ax.set_title("Ratio of boss efficiency to ideal efficiency", fontsize=16, pad=20)
ax.set_xlabel("Ks_decay [ cm ]", fontsize=16, labelpad=15)
ax.set_ylabel("boss / ideal", fontsize=16, labelpad=15)
ax.xaxis.set_label_coords(0.5, -0.12)
ax.yaxis.set_label_coords(-0.12, 0.5)
ax.tick_params(axis='x', labelsize=16, pad=8)
ax.tick_params(axis='y', labelsize=16, pad=8)
ax.set_ylim(0, 1.2)
plt.subplots_adjust(left=0.15, bottom=0.15)
ax.legend(fontsize=14, frameon=True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.savefig(save_path2, bbox_inches='tight')
plt.close()

# ===================== 图3：上下合并图 =====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), dpi=100)
ax1.errorbar(x_boss, y_boss, yerr=ey_boss, fmt='o', color='black', markersize=5, capsize=3, label='boss706a')
ax1.errorbar(x_ideal, y_ideal, yerr=ey_ideal, fmt='o', color='red', markersize=5, capsize=3, label='IdealTracking')
ax1.set_title("Ks reconstruction efficiency", fontsize=16)
ax1.set_ylabel("eff", fontsize=14)
ax1.set_ylim(0, 1.05)
ax1.legend()
ax1.grid(alpha=0.3)

ax2.errorbar(x_boss, ratio, yerr=ratio_error, fmt='o', color='blue', markersize=5, capsize=3, label='ratio')
ax2.axhline(1.0, color='red', linestyle='--', linewidth=2)
ax2.set_xlabel("Ks_decay [ cm ]", fontsize=14)
ax2.set_ylabel("boss / ideal", fontsize=14)
ax2.set_ylim(0, 1.2)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(save_path_both)
plt.close()

# ===================== 输出：x 比值 误差 (三列) =====================
print("\n" + "="*70)
print("  ✅ 比值 + 误差 数据 (x | ratio | error)")
print("="*70)
print(f"{'Ks_decay [cm]':>15} {'ratio':>15} {'error':>15}")
print("-"*70)
for xi, ri, ei in zip(x_boss, ratio, ratio_error):
    print(f"{xi:15.4f} {ri:15.6f} {ei:15.6f}")

# 保存到文本文件
np.savetxt(ratio_txt_path, 
           np.column_stack([x_boss, ratio, ratio_error]), 
           fmt="%.4f  %.6f  %.6f", 
           header="Ks_decay [cm]    boss/ideal ratio    ratio_error")

# ===================== 完成 =====================
print("\n" + "="*70)
print("  ✅ 全部生成完成：")
print(f"  1. 效率图: {save_path1}")
print(f"  2. 比值图: {save_path2}")
print(f"  3. 合并图: {save_path_both}")
print(f"  4. 比值+误差数据: {ratio_txt_path}")
print("="*70)