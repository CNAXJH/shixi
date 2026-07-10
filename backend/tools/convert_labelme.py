"""
LabelMe JSON → YOLO TXT 数据集格式转换脚本

功能：
    1. 解析 LabelMe JSON 标注文件
    2. 将 LabelMe 矩形标注转换为 YOLO TXT 格式
    3. 支持批量转换整个目录

使用方式：
    cd rsod-agent-platform/backend
    python tools/convert_labelme.py --input datasets/labelme/annotations --output datasets/labelme/yolo_dataset

LabelMe 标注格式：
    {
        "imagePath": "img.jpg",
        "imageWidth": 800,
        "imageHeight": 600,
        "shapes": [
            {
                "label": "class_name",
                "shape_type": "rectangle",
                "points": [[x1, y1], [x2, y2]]  // 左上角和右下角
            }
        ]
    }

YOLO 标注格式：
    class_id x_center y_center width height (归一化坐标)
"""

import argparse
import json
import os
from pathlib import Path


def labelme_to_yolo(json_dir: str, output_dir: str, class_mapping: dict) -> dict:
    """
    将 LabelMe JSON 格式转换为 YOLO TXT 格式

    参数：
        json_dir: LabelMe JSON 文件目录
        output_dir: 输出目录
        class_mapping: 类别映射字典 {class_name: class_id}

    返回：
        转换统计信息
    """
    os.makedirs(output_dir, exist_ok=True)

    stats = {"total": 0, "converted": 0, "skipped": 0}

    # 获取所有 JSON 文件
    json_files = [f for f in os.listdir(json_dir) if f.lower().endswith(".json")]
    if not json_files:
        print(f"警告: 目录 {json_dir} 下未找到 .json 文件")
        return stats

    stats["total"] = len(json_files)

    # 转换每个 JSON 文件
    for json_file in json_files:
        json_path = os.path.join(json_dir, json_file)

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                labelme_data = json.load(f)

            img_width = labelme_data.get("imageWidth")
            img_height = labelme_data.get("imageHeight")

            if not img_width or not img_height:
                print(f"警告: {json_file} 缺少图像尺寸信息")
                stats["skipped"] += 1
                continue

            yolo_lines = []
            shapes = labelme_data.get("shapes", [])

            for shape in shapes:
                label = shape.get("label")
                if label not in class_mapping:
                    print(f"警告: {json_file} 中类别 '{label}' 不在映射表中")
                    continue

                class_id = class_mapping[label]
                shape_type = shape.get("shape_type")

                if shape_type != "rectangle":
                    continue

                points = shape.get("points", [])
                if len(points) != 2:
                    continue

                # LabelMe 矩形：两个对角点
                (x1, y1), (x2, y2) = points

                # 确保 x1 < x2, y1 < y2
                xmin, xmax = sorted([x1, x2])
                ymin, ymax = sorted([y1, y2])

                # 边界值裁剪
                xmin = max(0, min(xmin, img_width))
                ymin = max(0, min(ymin, img_height))
                xmax = max(0, min(xmax, img_width))
                ymax = max(0, min(ymax, img_height))

                if xmax <= xmin or ymax <= ymin:
                    continue

                # 转换为 YOLO 格式
                x_center = (xmin + xmax) / 2.0 / img_width
                y_center = (ymin + ymax) / 2.0 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height

                yolo_lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} "
                    f"{width:.6f} {height:.6f}"
                )

            # 保存 YOLO 标注文件
            stem = Path(json_file).stem
            txt_file = os.path.join(output_dir, f"{stem}.txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

            stats["converted"] += 1

        except json.JSONDecodeError as e:
            print(f"错误: JSON 解析失败 {json_file}: {e}")
            stats["skipped"] += 1
        except Exception as e:
            print(f"错误: 转换失败 {json_file}: {e}")
            stats["skipped"] += 1

    return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="LabelMe JSON → YOLO TXT 转换工具")
    parser.add_argument("--input", "-i", required=True, help="LabelMe JSON 文件目录")
    parser.add_argument("--output", "-o", required=True, help="输出目录")
    parser.add_argument(
        "--classes",
        "-c",
        nargs="+",
        required=True,
        help="类别名称列表（按顺序映射为 0, 1, 2, ...）",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("LabelMe JSON → YOLO TXT 转换工具")
    print("=" * 60)

    if not os.path.exists(args.input):
        print(f"错误: 输入目录不存在: {args.input}")
        return

    # 构建类别映射
    class_mapping = {name: idx for idx, name in enumerate(args.classes)}
    print(f"\n类别映射:")
    for name, idx in class_mapping.items():
        print(f"  {idx}: {name}")

    # 执行转换
    print(f"\n转换中: {args.input} → {args.output}")
    stats = labelme_to_yolo(args.input, args.output, class_mapping)

    print(f"\n转换完成:")
    print(f"  总计: {stats['total']}")
    print(f"  成功: {stats['converted']}")
    print(f"  跳过: {stats['skipped']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
