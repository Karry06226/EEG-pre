"""
将N-best预测的pkl文件转换为txt格式
"""

import pickle
import argparse
import os


def convert_nbest_to_txt(pkl_path, output_path, metadata_path=None):
    """
    将N-best预测转换为txt文件
    
    Args:
        pkl_path: nbestPhonemes或nbestTranscriptions的pkl文件路径
        output_path: 输出txt文件路径
        metadata_path: 可选的metadata.pkl文件路径
    """
    # 加载N-best预测
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        nbest_data = pickle.load(f)
    
    # 加载元数据（如果提供）
    metadata = None
    if metadata_path and os.path.exists(metadata_path):
        print(f"Loading metadata from {metadata_path}...")
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
    
    # 写入txt文件
    print(f"Writing to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("N-BEST PREDICTIONS\n")
        f.write("=" * 80 + "\n\n")
        
        for trial_idx, predictions in enumerate(nbest_data):
            # 写入trial信息
            f.write(f"{'=' * 80}\n")
            f.write(f"TRIAL {trial_idx}\n")
            f.write(f"{'-' * 80}\n")
            
            # 如果有元数据，写入额外信息
            if metadata:
                f.write(f"Session:      {metadata['sessions'][trial_idx]}\n")
                f.write(f"Trial Name:   {metadata['trial_names'][trial_idx]}\n")
                
                if metadata['ground_truth_transcriptions'][trial_idx]:
                    f.write(f"Ground Truth: {metadata['ground_truth_transcriptions'][trial_idx]}\n")
                
                if metadata['ground_truth_phonemes'][trial_idx]:
                    f.write(f"GT Phonemes:  {metadata['ground_truth_phonemes'][trial_idx]}\n")
                
                f.write(f"{'-' * 80}\n")
            
            # 写入N-best预测
            f.write(f"N-BEST PREDICTIONS:\n\n")
            for rank, pred in enumerate(predictions, 1):
                f.write(f"  [{rank:2d}] {pred}\n")
            
            f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write(f"Total trials: {len(nbest_data)}\n")
        f.write("=" * 80 + "\n")
    
    print(f"✓ Conversion complete! Output saved to: {output_path}")


def convert_metadata_to_txt(metadata_path, output_path):
    """
    将metadata.pkl转换为txt文件
    """
    print(f"Loading {metadata_path}...")
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"Writing to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("METADATA SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        # 统计信息
        f.write(f"Total trials: {len(metadata['sessions'])}\n")
        f.write(f"Sessions: {set(metadata['sessions'])}\n")
        f.write("\n" + "=" * 80 + "\n\n")
        
        # 详细信息
        for i in range(len(metadata['sessions'])):
            f.write(f"Trial {i}:\n")
            f.write(f"  Session:      {metadata['sessions'][i]}\n")
            f.write(f"  Trial Name:   {metadata['trial_names'][i]}\n")
            
            if metadata['ground_truth_transcriptions'][i]:
                f.write(f"  GT Text:      {metadata['ground_truth_transcriptions'][i]}\n")
            
            if metadata['ground_truth_phonemes'][i]:
                f.write(f"  GT Phonemes:  {metadata['ground_truth_phonemes'][i]}\n")
            
            f.write("\n")
    
    print(f"✓ Conversion complete! Output saved to: {output_path}")


def convert_simple_format(pkl_path, output_path):
    """
    简化格式：只输出预测，不包含额外信息
    每个trial的预测用空行分隔
    """
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        nbest_data = pickle.load(f)
    
    print(f"Writing to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for trial_idx, predictions in enumerate(nbest_data):
            for rank, pred in enumerate(predictions, 1):
                f.write(f"{pred}\n")
            f.write("\n")  # 空行分隔不同trial
    
    print(f"✓ Conversion complete! Output saved to: {output_path}")


def convert_csv_format(pkl_path, output_path, metadata_path=None):
    """
    CSV格式：便于导入Excel或pandas
    """
    import csv
    
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        nbest_data = pickle.load(f)
    
    # 加载元数据
    metadata = None
    if metadata_path and os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
    
    print(f"Writing to {output_path}...")
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # 写入表头
        header = ['trial_id']
        if metadata:
            header.extend(['session', 'trial_name', 'ground_truth'])
        
        # 确定最大候选数
        max_candidates = max(len(preds) for preds in nbest_data)
        header.extend([f'candidate_{i+1}' for i in range(max_candidates)])
        
        writer.writerow(header)
        
        # 写入数据
        for trial_idx, predictions in enumerate(nbest_data):
            row = [trial_idx]
            
            if metadata:
                row.append(metadata['sessions'][trial_idx])
                row.append(metadata['trial_names'][trial_idx])
                row.append(metadata['ground_truth_transcriptions'][trial_idx] or '')
            
            row.extend(predictions)
            
            # 填充空白（如果某些trial的候选数少于max_candidates）
            while len(row) < len(header):
                row.append('')
            
            writer.writerow(row)
    
    print(f"✓ Conversion complete! Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Convert pkl files to txt format')
    parser.add_argument('--pkl_file', type=str, required=True,
                        help='Path to the pkl file (nbestPhonemes or nbestTranscriptions)')
    parser.add_argument('--metadata_file', type=str, default=None,
                        help='Path to the metadata pkl file (optional)')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Path to the output txt file (auto-generated if not specified)')
    parser.add_argument('--format', type=str, default='detailed', 
                        choices=['detailed', 'simple', 'csv'],
                        help='Output format: detailed (with metadata), simple (predictions only), csv')
    parser.add_argument('--convert_metadata', action='store_true',
                        help='Convert metadata.pkl to txt instead')
    
    args = parser.parse_args()
    
    # 自动生成输出文件名
    if args.output_file is None:
        base_name = os.path.splitext(args.pkl_file)[0]
        if args.format == 'csv':
            args.output_file = base_name + '.csv'
        else:
            args.output_file = base_name + '.txt'
    
    # 转换
    if args.convert_metadata:
        convert_metadata_to_txt(args.pkl_file, args.output_file)
    elif args.format == 'simple':
        convert_simple_format(args.pkl_file, args.output_file)
    elif args.format == 'csv':
        convert_csv_format(args.pkl_file, args.output_file, args.metadata_file)
    else:  # detailed
        convert_nbest_to_txt(args.pkl_file, args.output_file, args.metadata_file)


if __name__ == '__main__':
    main()