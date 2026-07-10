"""
YOLO 数据集验证脚本

功能：
    1. 检查数据集目录结构完整性
    2. 验证图像-标注文件配对
    3. 检查 YOLO 标注格式合规性
    4. 统计类别分布
    5. 检测空标注文件
    6. 验证 data.yaml 配置

使用方式：
    cd rsod-agent-platform/backend
    python tools/verify_dataset.py --dataset datasets/rsod/yolo_dataset

输出：
    详细的验证报告，包括错误、警告和统计信息
"""

import argparse
import os
from pathlib import Path

import yaml


def verify_dataset(dataset_dir: str) -> dict:
    """
    验证 YOLO 数据集完整性

    参数：
        dataset_dir: 数据集根目录

    返回：
        验证报告字典
    """
    report = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "total_images": 0,
            "total_labels": 0,
            "empty_labels": 0,
            "invalid_labels": 0,
            "class_distribution": {},
        },
    }

    # 1. 检查目录结构
    print("\n[1/6] 检查目录结构...")
    required_dirs = ["images/train", "images/val", "labels/train", "labels/val"]
    for dir_path in required_dirs:
        full_path = os.path.join(dataset_dir, dir_path)
        if not os.path.exists(full_path):
            report["errors"].append(f"缺少目录：{dir_path}")
            report["valid"] = False
            print(f"  ❌ 缺少: {dir_path}")
        else:
            print(f"  ✓ 存在: {dir_path}")

    if report["errors"]:
        return report

    # 2. 验证 data.yaml
    print("\n[2/6] 验证 data.yaml 配置...")
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        report["errors"].append("缺少 data.yaml 配置文件")
        report["valid"] = False
        print("  ❌ data.yaml 不存在")
    else:
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            if "names" not in data:
                report["errors"].append("data.yaml 缺少 names 字段")
                report["valid"] = False
                print("  ❌ 缺少 names 字段")
            elif not isinstance(data["names"], list):
                report["errors"].append("data.yaml 的 names 必须是列表")
                report["valid"] = False
                print("  ❌ names 字段格式错误")
            else:
                print(f"  ✓ 类别数量: {len(data['names'])}")
                for idx, name in enumerate(data["names"]):
                    print(f"    {idx}: {name}")
                    report["stats"]["class_distribution"][idx] = {"name": name, "count": 0}

        except Exception as e:
            report["errors"].append(f"data.yaml 解析失败：{str(e)}")
            report["valid"] = False
            print(f"  ❌ 解析失败: {e}")

    # 3. 检查图像-标注配对
    print("\n[3/6] 检查图像-标注文件配对...")
    for split in ["train", "val"]:
        img_dir = os.path.join(dataset_dir, "images", split)
        lbl_dir = os.path.join(dataset_dir, "labels", split)

        if not os.path.exists(img_dir):
            continue

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_files = [f for f in Path(img_dir).iterdir() if f.suffix.lower() in image_exts]

        report["stats"]["total_images"] += len(image_files)
        print(f"  {split}: {len(image_files)} 张图像")

        missing_labels = 0
        for img_file in image_files:
            label_file = Path(lbl_dir) / f"{img_file.stem}.txt"

            if not label_file.exists():
                report["warnings"].append(f"缺少标注文件：{split}/{img_file.name}")
                missing_labels += 1
                continue

            report["stats"]["total_labels"] += 1

        if missing_labels > 0:
            print(f"    ⚠ {missing_labels} 个图像缺少标注文件")

    # 4. 验证标注内容
    print("\n[4/6] 验证标注格式...")
    invalid_count = 0
    empty_count = 0

    for split in ["train", "val"]:
        lbl_dir = os.path.join(dataset_dir, "labels", split)
        if not os.path.exists(lbl_dir):
            continue

        label_files = list(Path(lbl_dir).glob("*.txt"))

        for label_file in label_files:
            try:
                with open(label_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                if not lines or all(line.strip() == "" for line in lines):
                    report["stats"]["empty_labels"] += 1
                    empty_count += 1
                    continue

                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    if len(parts) != 5:
                        report["warnings"].append(
                            f"标注格式错误：{split}/{label_file.name} 第 {line_num} 行"
                        )
                        report["stats"]["invalid_labels"] += 1
                        invalid_count += 1
                        continue

                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # 检查坐标范围
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                            report["warnings"].append(
                                f"坐标超出范围：{split}/{label_file.name} 第 {line_num} 行"
                            )
                            report["stats"]["invalid_labels"] += 1
                            invalid_count += 1

                        if not (0 <= width <= 1 and 0 <= height <= 1):
                            report["warnings"].append(
                                f"尺寸超出范围：{split}/{label_file.name} 第 {line_num} 行"
                            )
                            report["stats"]["invalid_labels"] += 1
                            invalid_count += 1

                        # 统计类别分布
                        if class_id in report["stats"]["class_distribution"]:
                            report["stats"]["class_distribution"][class_id]["count"] += 1

                    except ValueError:
                        report["warnings"].append(
                            f"标注数值错误：{split}/{label_file.name} 第 {line_num} 行"
                        )
                        report["stats"]["invalid_labels"] += 1
                        invalid_count += 1

            except Exception as e:
                report["warnings"].append(f"标注文件读取失败：{split}/{label_file.name} - {str(e)}")

    print(f"  空标注文件: {empty_count}")
    print(f"  无效标注: {invalid_count}")

    # 5. 统计类别分布
    print("\n[5/6] 类别分布统计:")
    for class_id, info in report["stats"]["class_distribution"].items():
        print(f"  {class_id} ({info['name']}): {info['count']} 个标注")

    # 6. 生成验证摘要
    print("\n[6/6] 验证摘要:")
    if report["errors"]:
        print(f"  ❌ 验证失败: {len(report['errors'])} 个错误")
        for error in report["errors"]:
            print(f"    - {error}")
    elif report["warnings"]:
        print(f"  ⚠ 验证通过，但有 {len(report['warnings'])} 个警告")
    else:
        print(f"  ✓ 验证通过")

    print(f"\n  总图像数: {report['stats']['total_images']}")
    print(f"  总标注数: {report['stats']['total_labels']}")
    print(f"  空标注: {report['stats']['empty_labels']}")
    print(f"  无效标注: {report['stats']['invalid_labels']}")

    return report


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLO 数据集验证工具")
    parser.add_argument("--dataset", "-d", required=True, help="数据集根目录")

    args = parser.parse_args()

    print("=" * 60)
    print("YOLO 数据集验证工具")
    print("=" * 60)

    if not os.path.exists(args.dataset):
        print(f"错误: 数据集目录不存在: {args.dataset}")
        return

    report = verify_dataset(args.dataset)

    print("\n" + "=" * 60)
    if report["valid"]:
        print("✓ 数据集验证通过")
    else:
        print("❌ 数据集验证失败")
    print("=" * 60)


if __name__ == "__main__":
    main()
