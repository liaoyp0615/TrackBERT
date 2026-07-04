# TrackBERT

## Dataset preparation
- `data_prepare/tracking_QA4BERT.py`: further clean and convert
    - input: cleaned `.csv` files from Liyan Qian
    - output: formatted `.txt` Q&A pair; question is hit maps; answer is sorted track hit lists

- `data_prepare/tracking_QA4BERT_Ks2pipi.py`: special for decay length processing

- `data_prepare/tracking_QA4BERT_trackPar.py`: special for track parameters prediction


## Training
BERT encoder + Transformer decoder + linear layer + CrossEntropyLoss
- `train/single_train.py`: main function for training (single sample) with generalizing test

- `train/mix_train.py`: training with mixed sample

- `train/ks_train.py`: special output for Ks sample

- `train/trk_predict_train.py`: *TBD*


## Evaluation
- `tools/model_seq_batch_eval_draw.py`
    - input: predicted/true `.txt` track candidates
    - output: visualized figure and performance (hit eff + purity / track eff)

- `tools/model_seq_batch_eval_draw_Ks2pipi.py`: special process for Ks sample

- `tools/model_seq_batch_eval_draw_trkPar.py`: special process for track parameters prediction

- `tools/draw_Ks2pipi_eff_only.py`: special process for Ks sample


## Comparison
- `ks_baseline/draw_eff.py`: draw the track effciency from single Ks
