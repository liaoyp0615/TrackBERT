source $(conda info --base)/etc/profile.d/conda.sh
conda activate venv

# 打印时间
echo "开始训练... 当前时间: $(date)"
# python3 try1_track_level.py
python3 try2_track_upgrade.py --eval --gpu 3
echo "训练完成!   当前时间: $(date)"