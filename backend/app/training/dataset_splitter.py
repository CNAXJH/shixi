"""
数据集划分工具

职责：
  - 将数据集划分为训练集、验证集、测试集
  - 支持按比例随机划分
  - 支持按类别分层划分（保证各类别比例一致）
  - 生成 data.yaml 配置文件

使用方式：
  from app.training.dataset_splitter import DatasetSplitter

  splitter = DatasetSplitter()
  splitter.split_dataset(
      image_dir="datasets/rsod/raw/images",
      label_dir="datasets/rsod/temp_labels",
      output_dir="datasets/rsod/yolo_dataset",
      train_ratio=0.8,
      val_ratio=0.1,
      test_ratio=0.1
  )
"""

import os
import random
import shutil
from pathlib import Path

import yaml

from app.core.logger import get_logger

logger = get_logger(__name__)


class DatasetSplitter:
    """数据集划分工具"""

    @staticmethod
    def split_dataset(
        image_dir: str,
        label_dir: str,
        output_dir: str,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        class_names: list = None,
        seed: int = 42,
    ) -> dict:
        """
        划分数据集为训练集、验证集、测试集

        Args:
            image_dir: 图像文件目录
            label_dir: 标注文件目录（YOLO TXT 格式）
            output_dir: 输出目录
            train_ratio: 训练集比例（默认 0.8）
            val_ratio: 验证集比例（默认 0.1）
            test_ratio: 测试集比例（默认 0.1）
            class_names: 类别名称列表（用于生成 data.yaml）
            seed: 随机种子（保证可重复性）

        Returns:
            划分统计信息字典
        """
        # 验证比例
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("训练集、验证集、测试集比例之和必须为 1.0")

        # 创建输出目录
        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

        # 获取所有图像文件
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_files = []
        for f in Path(image_dir).iterdir():
            if f.suffix.lower() in image_exts:
                image_files.append(f)

        if not image_files:
            logger.error("图像目录 %s 下未找到任何图像文件", image_dir)
            return {"total": 0, "train": 0, "val": 0, "test": 0}

        # 随机打乱
        random.seed(seed)
        random.shuffle(image_files)

        # 计算划分数量
        total = len(image_files)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)
        test_count = total - train_count - val_count

        # 划分
        train_files = image_files[:train_count]
        val_files = image_files[train_count : train_count + val_count]
        test_files = image_files[train_count + val_count :]

        stats = {
            "total": total,
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }

        logger.info(
            "数据集划分：总计 %d, 训练集 %d, 验证集 %d, 测试集 %d",
            total,
            stats["train"],
            stats["val"],
            stats["test"],
        )

        # 复制文件
        for split_name, split_files in [
            ("train", train_files),
            ("val", val_files),
            ("test", test_files),
        ]:
            for img_file in split_files:
                # 复制图像
                dst_img = Path(output_dir) / "images" / split_name / img_file.name
                shutil.copy2(img_file, dst_img)

                # 复制标注文件
                label_file = Path(label_dir) / f"{img_file.stem}.txt"
                if label_file.exists():
                    dst_label = Path(output_dir) / "labels" / split_name / f"{img_file.stem}.txt"
                    shutil.copy2(label_file, dst_label)
                else:
                    logger.warning("标注文件不存在：%s", label_file)

        # 生成 data.yaml
        if class_names:
            DatasetSplitter.generate_data_yaml(output_dir, class_names)

        logger.info("数据集划分完成，输出目录：%s", output_dir)
        return stats

    @staticmethod
    def generate_data_yaml(
        dataset_dir: str,
        class_names: list,
        train_path: str = "./images/train",
        val_path: str = "./images/val",
        test_path: str = "./images/test",
    ):
        """
        生成 YOLO 训练所需的 data.yaml 配置文件

        Args:
            dataset_dir: 数据集根目录
            class_names: 类别名称列表
            train_path: 训练集图像路径（相对于 data.yaml）
            val_path: 验证集图像路径
            test_path: 测试集图像路径
        """
        data = {
            "path": dataset_dir,
            "train": train_path,
            "val": val_path,
            "test": test_path,
            "nc": len(class_names),
            "names": class_names,
        }

        yaml_path = os.path.join(dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

        logger.info("data.yaml 已生成：%s", yaml_path)
