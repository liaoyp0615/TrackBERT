# 导入目录所有文件，选择 _pred.txt 结尾的文件进行评估
python3 ../tools/model_seq_batch_eval_draw.py --input ./round3_sort_model/predictions/*_pred.txt  --output ./figures/pred.pdf --max-files 10
python3 ../tools/model_seq_batch_eval_draw.py --input ./round3_sort_model/predictions/*_true.txt  --output ./figures/truth.pdf --max-files 10