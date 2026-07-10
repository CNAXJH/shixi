"""
YOLO 标注修复工具

功能：
    1. 检查并修复超出范围的坐标（0~1）
    2. 修复无效的边界框（宽或高为 0）
    3. 修复格式错误的标注行
    4. 生成修复报告

使用方式：
    cd rsod-agent-platform/backend
    python tools/fix_bbox.py --dataset datasets/rsod/yolo_dataset
"""

import argparse
import os
from pathlib import Path


def fix_yolo_labels(dataset_dir: str) -> dict:
    """
    修复 YOLO 标注文件
    
    Args:
        dataset_dir: 数据集根目录
    
    Returns:
        修复统计信息
    """
    stats = {
        "total_files": 0,
        "fixed_files": 0,
        "total_lines": 0,
        "fixed_lines": 0,
        "removed_lines": 0,
    }
    
    for split in ["train", "val", "test"]:
        lbl_dir = Path(dataset_dir) / "labels" / split
        if not lbl_dir.exists():
            continue
        
        label_files = list(lbl_dir.glob("*.txt"))
        stats["total_files"] += len(label_files)
        
        print(f"\n处理 {split} 集：{len(label_files)} 个标注文件")
        
        for label_file in label_files:
            try:
                with open(label_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                
                fixed_lines = []
                file_fixed = False
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    stats["total_lines"] += 1
                    parts = line.split()
                    
                    # 检查格式
                    if len(parts) != 5:
                        print(f"  ⚠ {label_file.name}:{line_num} 格式错误（{len(parts)} 个值），已移除")
                        stats["removed_lines"] += 1
                        file_fixed = True
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # 检查并修复坐标范围
                        needs_fix = False
                        
                        if not (0 <= x_center <= 1):
                            x_center = max(0, min(1, x_center))
                            needs_fix = True
                        
                        if not (0 <= y_center <= 1):
                            y_center = max(0, min(1, y_center))
                            needs_fix = True
                        
                        if not (0 <= width <= 1):
                            width = max(0, min(1, width))
                            needs_fix = True
                        
                        if not (0 <= height <= 1):
                            height = max(0, min(1, height))
                            needs_fix = True
                        
                        # 检查无效框
                        if width <= 0 or height <= 0:
                            print(f"  ⚠ {label_file.name}:{line_num} 无效框（宽或高为 0），已移除")
                            stats["removed_lines"] += 1
                            file_fixed = True
                            continue
                        
                        if needs_fix:
                            print(f"  ✓ {label_file.name}:{line_num} 坐标已修复")
                            stats["fixed_lines"] += 1
                            file_fixed = True
                        
                        fixed_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                        
                    except ValueError:
                        print(f"  ⚠ {label_file.name}:{line_num} 数值错误，已移除")
                        stats["removed_lines"] += 1
                        file_fixed = True
                
                # 写回修复后的文件
                if file_fixed:
                    with open(label_file, "w", encoding="utf-8") as f:
                        f.write("\n".join(fixed_lines))
                    stats["fixed_files"] += 1
                
            except Exception as e:
                print(f"  ❌ {label_file.name} 处理失败：{e}")
    
    return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLO 标注修复工具")
    parser.add_argument("--dataset", "-d", required=True, help="数据集根目录")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLO 标注修复工具")
    print("=" * 60)
    
    if not os.path.exists(args.dataset):
        print(f"错误：数据集目录不存在：{args.dataset}")
        return
    
    stats = fix_yolo_labels(args.dataset)
    
    print("\n" + "=" * 60)
    print("修复统计：")
    print(f"  总文件数：{stats['total_files']}")
    print(f"  修复文件数：{stats['fixed_files']}")
    print(f"  总标注行数：{stats['total_lines']}")
    print(f"  修复行数：{stats['fixed_lines']}")
    print(f"  移除行数：{stats['removed_lines']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
