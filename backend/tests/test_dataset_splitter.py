"""
数据集划分工具单元测试

测试 DatasetSplitter 类的数据集划分功能：
  - 按比例划分数据集
  - 生成 data.yaml 配置文件
  - 处理边界情况
"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from app.training.dataset_splitter import DatasetSplitter


class TestDatasetSplitter:
    """数据集划分测试"""

    def test_split_dataset_basic(self, tmp_dataset_dir):
        """测试基本的数据集划分功能"""
        # 创建测试数据
        image_dir = os.path.join(tmp_dataset_dir, "images")
        label_dir = os.path.join(tmp_dataset_dir, "labels")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        
        os.makedirs(image_dir)
        os.makedirs(label_dir)
        
        # 创建 10 个测试图像和标注
        for i in range(10):
            img_path = os.path.join(image_dir, f"img_{i}.jpg")
            lbl_path = os.path.join(label_dir, f"img_{i}.txt")
            
            Path(img_path).touch()
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("0 0.5 0.5 0.2 0.2\n")
        
        # 执行划分
        class_names = ["aircraft"]
        stats = DatasetSplitter.split_dataset(
            image_dir=image_dir,
            label_dir=label_dir,
            output_dir=output_dir,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            class_names=class_names,
        )
        
        # 验证结果
        assert stats["total"] == 10
        assert stats["train"] == 7
        assert stats["val"] == 2
        assert stats["test"] == 1
        
        # 验证输出目录结构
        assert os.path.exists(os.path.join(output_dir, "images", "train"))
        assert os.path.exists(os.path.join(output_dir, "images", "val"))
        assert os.path.exists(os.path.join(output_dir, "images", "test"))
        assert os.path.exists(os.path.join(output_dir, "labels", "train"))
        assert os.path.exists(os.path.join(output_dir, "labels", "val"))
        assert os.path.exists(os.path.join(output_dir, "labels", "test"))
        
        # 验证 data.yaml 已生成
        yaml_path = os.path.join(output_dir, "data.yaml")
        assert os.path.exists(yaml_path)
        
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        assert data["names"] == ["aircraft"]
        assert data["nc"] == 1

    def test_split_dataset_invalid_ratios(self, tmp_dataset_dir):
        """测试无效的比例参数"""
        image_dir = os.path.join(tmp_dataset_dir, "images")
        label_dir = os.path.join(tmp_dataset_dir, "labels")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        
        os.makedirs(image_dir)
        os.makedirs(label_dir)
        
        # 比例之和不为 1.0
        with pytest.raises(ValueError, match="比例之和必须为 1.0"):
            DatasetSplitter.split_dataset(
                image_dir=image_dir,
                label_dir=label_dir,
                output_dir=output_dir,
                train_ratio=0.5,
                val_ratio=0.2,
                test_ratio=0.2,  # 总和为 0.9
            )

    def test_split_dataset_empty_directory(self, tmp_dataset_dir):
        """测试空目录的情况"""
        image_dir = os.path.join(tmp_dataset_dir, "images")
        label_dir = os.path.join(tmp_dataset_dir, "labels")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        
        os.makedirs(image_dir)
        os.makedirs(label_dir)
        
        # 不创建任何文件
        stats = DatasetSplitter.split_dataset(
            image_dir=image_dir,
            label_dir=label_dir,
            output_dir=output_dir,
        )
        
        assert stats["total"] == 0
        assert stats["train"] == 0
        assert stats["val"] == 0
        assert stats["test"] == 0

    def test_generate_data_yaml(self, tmp_dataset_dir):
        """测试生成 data.yaml 配置文件"""
        class_names = ["aircraft", "oiltank", "storage_tank"]
        
        DatasetSplitter.generate_data_yaml(
            dataset_dir=tmp_dataset_dir,
            class_names=class_names,
        )
        
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        assert os.path.exists(yaml_path)
        
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        assert data["names"] == class_names
        assert data["nc"] == 3
        assert "train" in data
        assert "val" in data
        assert "test" in data

    def test_split_dataset_missing_labels(self, tmp_dataset_dir):
        """测试部分图像缺少标注的情况"""
        image_dir = os.path.join(tmp_dataset_dir, "images")
        label_dir = os.path.join(tmp_dataset_dir, "labels")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        
        os.makedirs(image_dir)
        os.makedirs(label_dir)
        
        # 创建 5 个图像，但只有 3 个标注
        for i in range(5):
            img_path = os.path.join(image_dir, f"img_{i}.jpg")
            Path(img_path).touch()
            
            if i < 3:
                lbl_path = os.path.join(label_dir, f"img_{i}.txt")
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("0 0.5 0.5 0.2 0.2\n")
        
        stats = DatasetSplitter.split_dataset(
            image_dir=image_dir,
            label_dir=label_dir,
            output_dir=output_dir,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
        )
        
        # 应该仍然能划分，但会警告缺少标注
        assert stats["total"] == 5
