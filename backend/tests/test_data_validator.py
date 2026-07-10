"""
数据验证器单元测试

测试 DataValidator 类的数据集验证功能：
  - 目录结构检查
  - 图像-标注配对验证
  - YOLO 格式合规性检查
  - 类别分布统计
  - data.yaml 验证
"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from app.training.data_validator import DataValidator


class TestValidateDataset:
    """数据集验证测试"""

    def test_validate_valid_dataset(self, tmp_dataset_dir):
        """测试验证有效的数据集"""
        # 创建完整的数据集结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建测试图像和标注
        for split in ["train", "val"]:
            for i in range(3):
                # 创建图像文件（空文件）
                img_path = os.path.join(tmp_dataset_dir, "images", split, f"img_{i}.jpg")
                Path(img_path).touch()

                # 创建标注文件
                label_path = os.path.join(tmp_dataset_dir, "labels", split, f"img_{i}.txt")
                with open(label_path, "w", encoding="utf-8") as f:
                    f.write("0 0.5 0.5 0.2 0.2\n")

        # 创建 data.yaml
        data_yaml = {
            "path": tmp_dataset_dir,
            "train": "images/train",
            "val": "images/val",
            "nc": 1,
            "names": ["aircraft"],
        }
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        # 执行验证
        report = DataValidator.validate_dataset(tmp_dataset_dir)

        # 验证结果
        assert report["valid"] is True
        assert len(report["errors"]) == 0
        assert report["stats"]["total_images"] == 6  # 3 train + 3 val
        assert report["stats"]["total_labels"] == 6
        assert report["stats"]["invalid_labels"] == 0

    def test_validate_missing_directories(self, tmp_dataset_dir):
        """测试缺少必需目录的情况"""
        # 只创建部分目录
        os.makedirs(os.path.join(tmp_dataset_dir, "images", "train"))
        # 缺少 labels/train, images/val, labels/val

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["valid"] is False
        assert len(report["errors"]) > 0

    def test_validate_missing_data_yaml(self, tmp_dataset_dir):
        """测试缺少 data.yaml 的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 不创建 data.yaml
        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["valid"] is False
        assert any("data.yaml" in err for err in report["errors"])

    def test_validate_invalid_yaml_format(self, tmp_dataset_dir):
        """测试 data.yaml 格式错误的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建缺少 names 字段的 data.yaml
        data_yaml = {"path": tmp_dataset_dir}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["valid"] is False
        assert any("names" in err for err in report["errors"])

    def test_validate_missing_labels(self, tmp_dataset_dir):
        """测试图像缺少标注文件的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建图像但不创建标注
        for split in ["train", "val"]:
            for i in range(2):
                img_path = os.path.join(tmp_dataset_dir, "images", split, f"img_{i}.jpg")
                Path(img_path).touch()

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        # 应该有警告但不影响整体有效性
        assert len(report["warnings"]) > 0
        assert report["stats"]["total_images"] == 4
        assert report["stats"]["total_labels"] == 0

    def test_validate_invalid_yolo_format(self, tmp_dataset_dir):
        """测试 YOLO 标注格式错误的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建图像和格式错误的标注
        img_path = os.path.join(tmp_dataset_dir, "images", "train", "img_0.jpg")
        Path(img_path).touch()

        label_path = os.path.join(tmp_dataset_dir, "labels", "train", "img_0.txt")
        with open(label_path, "w", encoding="utf-8") as f:
            # 错误的格式：只有 4 个值而不是 5 个
            f.write("0 0.5 0.5 0.2\n")

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["stats"]["invalid_labels"] > 0

    def test_validate_out_of_range_coordinates(self, tmp_dataset_dir):
        """测试坐标超出范围的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建图像和坐标超出范围的标注
        img_path = os.path.join(tmp_dataset_dir, "images", "train", "img_0.jpg")
        Path(img_path).touch()

        label_path = os.path.join(tmp_dataset_dir, "labels", "train", "img_0.txt")
        with open(label_path, "w", encoding="utf-8") as f:
            # x_center > 1
            f.write("0 1.5 0.5 0.2 0.2\n")

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["stats"]["invalid_labels"] > 0

    def test_validate_empty_labels(self, tmp_dataset_dir):
        """测试空标注文件的情况"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建图像和空标注
        img_path = os.path.join(tmp_dataset_dir, "images", "train", "img_0.jpg")
        Path(img_path).touch()

        label_path = os.path.join(tmp_dataset_dir, "labels", "train", "img_0.txt")
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("")  # 空文件

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        assert report["stats"]["empty_labels"] > 0

    def test_validate_class_distribution(self, tmp_dataset_dir):
        """测试类别分布统计"""
        # 创建完整目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(tmp_dataset_dir, "images", split))
            os.makedirs(os.path.join(tmp_dataset_dir, "labels", split))

        # 创建图像和多类别标注
        img_path = os.path.join(tmp_dataset_dir, "images", "train", "img_0.jpg")
        Path(img_path).touch()

        label_path = os.path.join(tmp_dataset_dir, "labels", "train", "img_0.txt")
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")
            f.write("1 0.6 0.6 0.2 0.2\n")
            f.write("0 0.7 0.7 0.2 0.2\n")

        # 创建 data.yaml
        data_yaml = {"names": ["aircraft", "oiltank"]}
        yaml_path = os.path.join(tmp_dataset_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        report = DataValidator.validate_dataset(tmp_dataset_dir)

        # 验证类别分布
        assert report["stats"]["class_distribution"][0]["count"] == 2  # aircraft
        assert report["stats"]["class_distribution"][1]["count"] == 1  # oiltank


class TestValidateSingleImage:
    """单张图像验证测试"""

    def test_validate_valid_single_image(self, tmp_dataset_dir):
        """测试验证有效的单张图像"""
        img_path = os.path.join(tmp_dataset_dir, "test.jpg")
        label_path = os.path.join(tmp_dataset_dir, "test.txt")

        Path(img_path).touch()
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")

        result = DataValidator.validate_single_image(img_path, label_path)

        assert result["valid"] is True
        assert len(result["errors"]) == 0
        assert len(result["objects"]) == 1

    def test_validate_missing_image(self, tmp_dataset_dir):
        """测试图像文件不存在的情况"""
        img_path = os.path.join(tmp_dataset_dir, "nonexistent.jpg")
        label_path = os.path.join(tmp_dataset_dir, "test.txt")

        result = DataValidator.validate_single_image(img_path, label_path)

        assert result["valid"] is False
        assert len(result["errors"]) > 0

    def test_validate_missing_label(self, tmp_dataset_dir):
        """测试标注文件不存在的情况"""
        img_path = os.path.join(tmp_dataset_dir, "test.jpg")
        label_path = os.path.join(tmp_dataset_dir, "nonexistent.txt")

        Path(img_path).touch()

        result = DataValidator.validate_single_image(img_path, label_path)

        # 缺少标注文件是警告，不是错误
        assert len(result["warnings"]) > 0

    def test_validate_multiple_objects(self, tmp_dataset_dir):
        """测试多个目标的验证"""
        img_path = os.path.join(tmp_dataset_dir, "test.jpg")
        label_path = os.path.join(tmp_dataset_dir, "test.txt")

        Path(img_path).touch()
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("0 0.5 0.5 0.2 0.2\n")
            f.write("1 0.6 0.6 0.2 0.2\n")
            f.write("0 0.7 0.7 0.2 0.2\n")

        result = DataValidator.validate_single_image(img_path, label_path)

        assert result["valid"] is True
        assert len(result["objects"]) == 3
