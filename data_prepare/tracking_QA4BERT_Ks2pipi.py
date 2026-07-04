import pandas as pd
import numpy as np
import os
from pathlib import Path
from io import StringIO

def process_single_run_event(df_run_event, run_id, event_id, output_dir, sep_value=999.0):
    """
    处理单个run-event的数据

    参数:
    df_run_event: 单个run-event的DataFrame
    run_id: run编号
    event_id: event编号
    output_dir: 输出目录
    sep_value: 分隔符向量的特殊值

    返回:
    question_sequence: Question序列（输入，按phi扇形区域排序）
    answer_sequence: Answer序列（输出，按phi扇形区域排序+分隔符）
    """
    # ====================== 统一计算phi角与20扇形区域 ======================
    df_process = df_run_event.copy()
    # 1. 计算极角 phi = atan2(middleY, middleX)，范围 [-π, π]
    df_process['phi'] = np.arctan2(df_process['middleY'], df_process['middleX'])
    # 2. 归一化到 [0, 2π) 便于分区
    df_process['phi_normalized'] = df_process['phi'] % (2 * np.pi)
    # 3. 划分为20个均等扇形区域 (区域编号：0~19)
    NUM_REGIONS = 40
    region_angle = 2 * np.pi / NUM_REGIONS
    df_process['phi_region'] = (df_process['phi_normalized'] / region_angle).astype(int)

    # 计算每个hit的decay_length：PID=±211 用其 initialPos 算距IP的距离，其余记 -1
    has_pos_cols = all(c in df_process.columns for c in ['PID', 'initialPosX', 'initialPosY', 'initialPosZ'])
    if has_pos_cols:
        is_pion = df_process['PID'].isin([211, -211])
        r = np.sqrt(df_process['initialPosX']**2 + df_process['initialPosY']**2 + df_process['initialPosZ']**2)
        df_process['decay_length'] = np.where(is_pion, r, -1.0)
    else:
        df_process['decay_length'] = -1.0

    # ====================== 核心修改：双排序规则分离 ======================
    # 1. 输入(Question)排序规则：phi扇形区域 → scaledFltLen → gid (无trackIndex)
    df_question_sorted = df_process.sort_values(['phi_region', 'scaledFltLen', 'gid'])
    # 2. 输出(Answer)排序规则：trackIndex → phi扇形区域 → scaledFltLen → gid (带轨道分组)
    df_answer_sorted = df_process.sort_values(['trackIndex', 'phi_region', 'scaledFltLen', 'gid'])
    # ======================================================================

    # 1. 创建Question序列（输入：严格按 phi区域 → scaledFltLen → gid 排序）
    question_sequence = []
    for _, row in df_question_sorted.iterrows():
        vector = [
            float(row['trackIndex']),
            float(row['layer']),
            float(row['wire']),
            float(row['localLayer']),
            float(row['sLayer']),
            float(row['rawDriftDist']),
            float(row['rawDriftDistErr']),
            float(row['middleX']),
            float(row['middleY']),
            float(row['decay_length'])
        ]
        question_sequence.append(vector)

    # 2. 创建Answer序列（输出：按 trackIndex分组+phi区域排序，插入分隔符）
    answer_sequence = []
    unique_track_indices = sorted(df_answer_sorted['trackIndex'].unique())
    sep_vector = [sep_value] * 10  # 10维分隔符向量

    for i, track_idx in enumerate(unique_track_indices):
        # 提取当前trackIndex的排序后数据
        track_data = df_answer_sorted[df_answer_sorted['trackIndex'] == track_idx]

        # 构建Answer向量
        for _, row in track_data.iterrows():
            vector = [
                float(row['trackIndex']),
                float(row['layer']),
                float(row['wire']),
                float(row['localLayer']),
                float(row['sLayer']),
                float(row['rawDriftDist']),
                float(row['rawDriftDistErr']),
                float(row['middleX']),
                float(row['middleY']),
                float(row['decay_length'])
            ]
            answer_sequence.append(vector)

        # 非最后一个trackIndex，添加分隔符
        if i < len(unique_track_indices) - 1:
            answer_sequence.append(sep_vector)

    # 3. 保存文件（格式完全不变）
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Question文件（输入排序后结果）
    question_file = output_dir / f"Run_{run_id}_Event_{event_id}_Q_Seq.txt"
    with open(question_file, 'w') as f:
        for vector in question_sequence:
            f.write(','.join([str(x) for x in vector]) + '\n')
    
    # Answer文件（输出排序后结果+分隔符）
    answer_file = output_dir / f"Run_{run_id}_Event_{event_id}_A_Seq.txt"
    with open(answer_file, 'w') as f:
        for vector in answer_sequence:
            f.write(','.join([str(x) for x in vector]) + '\n')

    return question_sequence, answer_sequence, question_file, answer_file


def process_single_run_event_data(df_run_event, run_id, event_id, output_dir, sep_value=999.0):
    """
    处理单个run-event的数据（适用于data类型，去除trackIndex和scaledFltLen）

    参数:
    df_run_event: 单个run-event的DataFrame
    run_id: run编号
    event_id: event编号
    output_dir: 输出目录
    sep_value: 分隔符向量的特殊值

    返回:
    question_sequence: Question序列（输入，按phi扇形区域排序）
    answer_sequence: Answer序列（输出，按phi扇形区域排序+分隔符）
    """
    # 1. 计算极角 phi = atan2(middleY, middleX)，范围 [-π, π]
    df_process = df_run_event.copy()
    df_process['phi'] = np.arctan2(df_process['middleY'], df_process['middleX'])
    # 2. 归一化到 [0, 2π) 便于分区
    df_process['phi_normalized'] = df_process['phi'] % (2 * np.pi)
    # 3. 划分为20个均等扇形区域 (区域编号：0~19)
    NUM_REGIONS = 40
    region_angle = 2 * np.pi / NUM_REGIONS
    df_process['phi_region'] = (df_process['phi_normalized'] / region_angle).astype(int)

    # 计算每个hit的decay_length：PID=±211 用其 initialPos 算距IP的距离，其余记 -1
    has_pos_cols = all(c in df_process.columns for c in ['PID', 'initialPosX', 'initialPosY', 'initialPosZ'])
    if has_pos_cols:
        is_pion = df_process['PID'].isin([211, -211])
        r = np.sqrt(df_process['initialPosX']**2 + df_process['initialPosY']**2 + df_process['initialPosZ']**2)
        df_process['decay_length'] = np.where(is_pion, r, -1.0)
    else:
        df_process['decay_length'] = -1.0

    # 输入(Question)排序规则：phi扇形区域 → gid (无trackIndex和scaledFltLen)
    df_question_sorted = df_process.sort_values(['phi_region', 'gid'])

    # 创建Question序列（输入：严格按 phi区域 → gid 排序）
    question_sequence = []
    for _, row in df_question_sorted.iterrows():
        vector = [
            float(row['trackIndex']),
            float(row['layer']),
            float(row['wire']),
            float(row['localLayer']),
            float(row['sLayer']),
            float(row['rawDriftDist']),
            float(row['rawDriftDistErr']),
            float(row['middleX']),
            float(row['middleY']),
            float(row['decay_length'])
        ]
        question_sequence.append(vector)
    
    # 保存文件（格式完全不变）
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Question文件（输入排序后结果）
    question_file = output_dir / f"Run_{run_id}_Event_{event_id}_Q_Seq.txt"
    with open(question_file, 'w') as f:
        for vector in question_sequence:
            f.write(','.join([str(x) for x in vector]) + '\n')
            
    return question_sequence, question_file


def batch_process_csv(file_path, output_dir="output_sequences", sep_value=999.0, type="mc"):
    """
    批量处理CSV文件，按run和event分组处理。
    """
    with open(file_path, 'r') as f:
            content = f.read()

    lines = content.split('\n')
    if lines and not lines[0].strip().endswith(','):
        lines[0] = lines[0].strip() + ','

    df = pd.read_csv(StringIO('\n'.join(lines)), engine='python', skipinitialspace=True)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    print(f"CSV文件总数据行数: {len(df)}")
    print(f"CSV文件列名: {df.columns.tolist()}")

    required_cols = ['run', 'event', 'trackIndex', 'gid', 'scaledFltLen', 'layer', 'wire',
                     'localLayer', 'sLayer', 'rawDriftDist', 'rawDriftDistErr',
                     'middleX', 'middleY']
    if type == "data":
        required_cols.remove('scaledFltLen')

    print(f"处理类型: {type}")
    print(f"必需列: {required_cols}")

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        # 该列补0.0
        for col in missing_cols:
            df[col] = 0.0
        print(f"警告: CSV文件中缺少列 {missing_cols}，已用0.0填充")

    grouped = df.groupby(['run', 'event'])
    print(f"\n共发现 {len(grouped)} 个run-event组合")

    results = []
    processed_count = 0

    for (run_id, event_id), group_df in grouped:
        try:
            if type == "mc":
                question_seq, answer_seq, q_file, a_file = process_single_run_event(
                    group_df, run_id, event_id, output_dir, sep_value
                )
            elif type == "data":
                question_seq, q_file = process_single_run_event_data(
                    group_df, run_id, event_id, output_dir, sep_value
                )
            else:
                raise ValueError(f"未知的type参数: {type}")
            
            result_info = {
                'run': run_id,
                'event': event_id,
                'question_seq_len': len(question_seq),
                'question_file': str(q_file),
                'vector_dimension': len(question_seq[0]) if question_seq else 0
            }
            
            if type == "mc":
                result_info['answer_seq_len'] = len(answer_seq)
                result_info['answer_file'] = str(a_file)
                result_info['unique_track_indices'] = sorted(group_df['trackIndex'].unique())
            
            results.append(result_info)
            
            # print(f"  生成文件: {q_file.name}")
            # print(f"  生成文件: {a_file.name}")
            # print(f"  Question排序: phi区域 → scaledFltLen → gid")
            # print(f"  Answer排序: trackIndex → phi区域 → scaledFltLen → gid")
            
            processed_count += 1
            
        except Exception as e:
            print(f"  处理 Run={run_id}, Event={event_id} 时出错: {e}")
    
    print(f"\n{'='*60}")
    print(f"处理完成！成功处理 {processed_count} 个run-event组合")

    return results

def generate_summary_report(results, output_dir="output_sequences"):
    """生成处理结果摘要报告"""
    if not results:
        print("没有处理结果可生成报告")
        return
    
    summary_file = Path(output_dir) / "processing_summary.csv"
    summary_df = pd.DataFrame(results)
    summary_df = summary_df[['run', 'event', 'question_seq_len', 'answer_seq_len', 
                            'vector_dimension', 'question_file', 'answer_file']]
    summary_df.to_csv(summary_file, index=False)
    print(f"处理摘要已保存到: {summary_file}")
    
    print(f"\n{'='*60}")
    print("处理结果统计:")
    print(f"总处理事件数: {len(results)}")
    print(f"Question序列平均长度: {summary_df['question_seq_len'].mean():.2f}")
    print(f"Answer序列平均长度: {summary_df['answer_seq_len'].mean():.2f}")
    return summary_file

def batch_process_multiple_csv(csv_files, output_base_dir="batch_output", type="mc"):
    """批量处理多个CSV文件"""
    all_results = []

    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"文件不存在: {csv_file}")
            continue

        print(f"\n{'='*60}")
        print(f"处理文件: {csv_file}")
        print(f"{'='*60}")

        csv_name = Path(csv_file).stem
        output_dir = Path(output_base_dir) / csv_name

        try:
            results = batch_process_csv(csv_file, output_dir=str(output_dir), type=type)
            all_results.extend(results)
            generate_summary_report(results, str(output_dir))
            print(f"文件 {csv_file} 处理完成")
            
        except Exception as e:
            print(f"处理文件 {csv_file} 时出错: {e}")
    
    if all_results:
        total_summary_df = pd.DataFrame(all_results)
        total_summary_file = Path(output_base_dir) / "total_processing_summary.csv"
        total_summary_df.to_csv(total_summary_file, index=False)
        print(f"\n总摘要已保存到: {total_summary_file}")
        print(f"总处理事件数: {len(all_results)}")
        
    return all_results


# 主程序（使用方式不变）
if __name__ == "__main__":
    # csv_files = ["../../datasets/pipiJpsi_0_0.csv", "../../datasets/pipiJpsi_9_0.csv"]
    # for i in range(10):  # 示例：只处理前10个文件
    #     csv_file = f"../../datasets/pipiJpsi_9{i}_0.csv"
    #     csv_files.append(csv_file)
        
    # csv_files = ["../../datasets/single_pi+_3_0.csv"]
    # for i in range(10):  # 示例：只处理前10个文件
    #     csv_file = f"../../datasets/single_pi+_3{i}_0.csv"
    #     csv_files.append(csv_file)
    
    # csv_files = ["../../datasets/multi_4_0.csv"]
    # for i in range(10):  # 示例：只处理前10个文件
    #     csv_file = f"../../datasets/multi_4{i}_0.csv"
    #     csv_files.append(csv_file)

    # csv_files = []
    # for i in range(6):
    #     csv_file = f"../../datasets/low_pt/e/single_sim_03{i}_0.csv"
    #     print(f"添加文件: {csv_file}")
    #     csv_files.append(csv_file)

    # # from 1 to 4
    # for i in range(1, 5):
    #     csv_file = f"../../datasets/low_pt/pipipipi/multi_sim_00{i}_0.csv"
    #     print(f"添加文件: {csv_file}")
    #     csv_files.append(csv_file)
    
    # csv_files = ["../../datasets/data/data_001_0.csv"]
    # type = "data"
    # output_base_dir = "batch_scanformat_data"

    csv_files = []
    for i in range(180):
        csv_file = f"../../datasets/ks_pipi/Ks_pipi_{i}_0.csv"
        print(f"添加文件: {csv_file}")
        csv_files.append(csv_file)
    output_base_dir = "batch_scanformat_ks_pipi"

    batch_process_multiple_csv(csv_files, output_base_dir=output_base_dir)
    

