"""
数据集验证工具

职责：
  - 验证 YOLO 数据集格式是否正确
  - 检查图像-标注文件配对
  - 验证标注坐标是否在合法范围内
  - 统计类别分布
  - 检测空标注文件
  - 验证 data.yaml 配置

使用方式：
  from app.training.data_validator import DataValidator

  validator = DataValidator()
  report = validator.validate_dataset("datasets/rsod/yolo_dataset")
"""

import os
from pathlib import Path

import yaml

from app.core.logger import get_logger

logger = get_logger(__name__)


class DataValidator:
    """数据集验证工具"""

    @staticmethod
    def validate_dataset(dataset_dir: str) -> dict:
        """
        验证 YOLO 数据集完整性

        检查项目：
          1. 目录结构完整性
          2. 图像-标注文件配对
          3. YOLO 格式合规性
          4. 类别分布统计
          5. 空标注检测
          6. data.yaml 验证

        Args:
            dataset_dir: 数据集根目录

        Returns:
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
        required_dirs = ["images/train", "images/val", "labels/train", "labels/val"]
        for dir_path in required_dirs:
            full_path = os.path.join(dataset_dir, dir_path)
            if not os.path.exists(full_path):
                report["errors"].append(f"缺少目录：{dir_path}")
                report["valid"] = False

        if report["errors"]:
            return report

        # 2. 验证 data.yaml
        yaml_path = os.path.join(dataset_dir, "data.yaml")
        if not os.path.exists(yaml_path):
            report["errors"].append("缺少 data.yaml 配置文件")
            report["valid"] = False
        else:
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)

                if "names" not in data:
                    report["errors"].append("data.yaml 缺少 names 字段")
                    report["valid"] = False
                elif not isinstance(data["names"], list):
                    report["errors"].append("data.yaml 的 names 必须是列表")
                    report["valid"] = False
                else:
                    # 初始化类别分布统计
                    for idx, name in enumerate(data["names"]):
                        report["stats"]["class_distribution"][idx] = {"name": name, "count": 0}

            except Exception as e:
                report["errors"].append(f"data.yaml 解析失败：{str(e)}")
                report["valid"] = False

        # 3. 检查图像-标注配对
        for split in ["train", "val"]:
            img_dir = os.path.join(dataset_dir, "images", split)
            lbl_dir = os.path.join(dataset_dir, "labels", split)

            if not os.path.exists(img_dir):
                continue

            image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            image_files = [f for f in Path(img_dir).iterdir() if f.suffix.lower() in image_exts]

            report["stats"]["total_images"] += len(image_files)

            for img_file in image_files:
                label_file = Path(lbl_dir) / f"{img_file.stem}.txt"

                if not label_file.exists():
                    report["warnings"].append(f"缺少标注文件：{split}/{img_file.name}")
                    continue

                report["stats"]["total_labels"] += 1

                # 验证标注内容
                try:
                    with open(label_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()

                    if not lines or all(line.strip() == "" for line in lines):
                        report["stats"]["empty_labels"] += 1
                        continue

                    for line_num, line in enumerate(lines, 1):
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split()
                        if len(parts) != 5:
                            report["warnings"].append(
                                f"标注格式错误：{split}/{img_file.stem}.txt 第 {line_num} 行"
                            )
                            report["stats"]["invalid_labels"] += 1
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
                                    f"坐标超出范围：{split}/{img_file.stem}.txt 第 {line_num} 行"
                                )
                                report["stats"]["invalid_labels"] += 1

                            if not (0 <= width <= 1 and 0 <= height <= 1):
                                report["warnings"].append(
                                    f"尺寸超出范围：{split}/{img_file.stem}.txt 第 {line_num} 行"
                                )
                                report["stats"]["invalid_labels"] += 1

                            # 统计类别分布
                            if class_id in report["stats"]["class_distribution"]:
                                report["stats"]["class_distribution"][class_id]["count"] += 1

                        except ValueError:
                            report["warnings"].append(
                                f"标注数值错误：{split}/{img_file.stem}.txt 第 {line_num} 行"
                            )
                            report["stats"]["invalid_labels"] += 1

                except Exception as e:
                    report["warnings"].append(f"标注文件读取失败：{split}/{img_file.stem}.txt - {str(e)}")

        # 4. 生成验证摘要
        if report["errors"]:
            logger.error("数据集验证失败：%s", report["errors"])
        elif report["warnings"]:
            logger.warning("数据集验证通过，但有 %d 个警告", len(report["warnings"]))
        else:
            logger.info("数据集验证通过：%d 张图像，%d 个标注",
                       report["stats"]["total_images"],
                       report["stats"]["total_labels"])

        return report

    @staticmethod
    def validate_single_image(image_path: str, label_path: str) -> dict:
        """
        验证单张图像的标注

        Args:
            image_path: 图像文件路径
            label_path: 标注文件路径

        Returns:
            验证结果字典
        """
        result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "objects": [],
        }

        if not os.path.exists(image_path):
            result["errors"].append(f"图像文件不存在：{image_path}")
            result["valid"] = False
            return result

        if not os.path.exists(label_path):
            result["warnings"].append(f"标注文件不存在：{label_path}")
            return result

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    result["errors"].append(f"第 {line_num} 行格式错误")
                    result["valid"] = False
                    continue

                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    obj = {
                        "class_id": class_id,
                        "x_center": x_center,
                        "y_center": y_center,
                        "width": width,
                        "height": height,
                    }
                    result["objects"].append(obj)

                    # 检查坐标范围
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                        result["warnings"].append(f"第 {line_num} 行中心点坐标超出范围")

                    if not (0 <= width <= 1 and 0 <= height <= 1):
                        result["warnings"].append(f"第 {line_num} 行尺寸超出范围")

                except ValueError:
                    result["errors"].append(f"第 {line_num} 行数值错误")
                    result["valid"] = False

        except Exception as e:
            result["errors"].append(f"标注文件读取失败：{str(e)}")
            result["valid"] = False

        return result
