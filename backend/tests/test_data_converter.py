"""
数据转换器单元测试

测试 DataConverter 类的各种格式转换功能：
  - VOC XML → YOLO TXT
  - COCO JSON → YOLO TXT
  - LabelMe JSON → YOLO TXT
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

from app.training.data_converter import DataConverter


class TestVOCtoYOLO:
    """VOC XML → YOLO TXT 转换测试"""

    def test_voc_to_yolo_basic(self, tmp_dataset_dir, sample_voc_xml):
        """测试基本的 VOC 转换功能"""
        # 准备测试数据
        xml_dir = os.path.join(tmp_dataset_dir, "xml")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        os.makedirs(xml_dir)

        # 写入示例 XML 文件
        xml_file = os.path.join(xml_dir, "test_image.xml")
        with open(xml_file, "w", encoding="utf-8") as f:
            f.write(sample_voc_xml)

        # 执行转换
        class_mapping = {"aircraft": 0, "oiltank": 1}
        stats = DataConverter.voc_to_yolo(xml_dir, output_dir, class_mapping)

        # 验证结果
        assert stats["total"] == 1
        assert stats["converted"] == 1
        assert stats["skipped"] == 0

        # 验证输出文件
        output_file = os.path.join(output_dir, "test_image.txt")
        assert os.path.exists(output_file)

        # 验证标注内容
        with open(output_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) == 2  # 两个目标

        # 验证第一个目标（aircraft）
        parts = lines[0].strip().split()
        assert parts[0] == "0"  # class_id
        assert float(parts[1]) == pytest.approx(0.25, rel=1e-3)  # x_center
        assert float(parts[2]) == pytest.approx(0.333, rel=1e-3)  # y_center
        assert float(parts[3]) == pytest.approx(0.25, rel=1e-3)  # width
        assert float(parts[4]) == pytest.approx(0.333, rel=1e-3)  # height

    def test_voc_to_yolo_missing_size(self, tmp_dataset_dir):
        """测试缺少图像尺寸的 XML"""
        xml_dir = os.path.join(tmp_dataset_dir, "xml")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        os.makedirs(xml_dir)

        # 写入缺少 size 的 XML
        xml_content = """<?xml version="1.0"?>
<annotation>
    <object>
        <name>aircraft</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>100</ymin>
            <xmax>300</xmax>
            <ymax>300</ymax>
        </bndbox>
    </object>
</annotation>
"""
        xml_file = os.path.join(xml_dir, "test.xml")
        with open(xml_file, "w", encoding="utf-8") as f:
            f.write(xml_content)

        class_mapping = {"aircraft": 0}
        stats = DataConverter.voc_to_yolo(xml_dir, output_dir, class_mapping)

        assert stats["total"] == 1
        assert stats["converted"] == 0
        assert stats["skipped"] == 1

    def test_voc_to_yolo_unknown_class(self, tmp_dataset_dir):
        """测试未知类别的处理"""
        xml_dir = os.path.join(tmp_dataset_dir, "xml")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        os.makedirs(xml_dir)

        xml_content = """<?xml version="1.0"?>
<annotation>
    <size>
        <width>800</width>
        <height>600</height>
    </size>
    <object>
        <name>unknown_class</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>100</ymin>
            <xmax>300</xmax>
            <ymax>300</ymax>
        </bndbox>
    </object>
</annotation>
"""
        xml_file = os.path.join(xml_dir, "test.xml")
        with open(xml_file, "w", encoding="utf-8") as f:
            f.write(xml_content)

        class_mapping = {"aircraft": 0}
        stats = DataConverter.voc_to_yolo(xml_dir, output_dir, class_mapping)

        assert stats["total"] == 1
        assert stats["converted"] == 1  # 文件被转换，但目标被跳过
        assert stats["skipped"] == 0

        # 验证输出文件为空
        output_file = os.path.join(output_dir, "test.txt")
        with open(output_file, "r", encoding="utf-8") as f:
            content = f.read()
        assert content.strip() == ""


class TestCOCOtoYOLO:
    """COCO JSON → YOLO TXT 转换测试"""

    def test_coco_to_yolo_basic(self, tmp_dataset_dir, sample_coco_json):
        """测试基本的 COCO 转换功能"""
        # 准备测试数据
        json_file = os.path.join(tmp_dataset_dir, "coco.json")
        output_dir = os.path.join(tmp_dataset_dir, "output")

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(sample_coco_json, f)

        # 执行转换
        stats = DataConverter.coco_to_yolo(json_file, output_dir)

        # 验证结果
        assert stats["total"] == 1
        assert stats["converted"] == 1
        assert stats["skipped"] == 0

        # 验证输出文件
        output_file = os.path.join(output_dir, "test_image.txt")
        assert os.path.exists(output_file)

        # 验证标注内容
        with open(output_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) == 2  # 两个目标

    def test_coco_to_yolo_invalid_bbox(self, tmp_dataset_dir):
        """测试无效边界框的处理"""
        coco_data = {
            "images": [{"id": 1, "file_name": "test.jpg", "width": 800, "height": 600}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100]},  # 不完整的 bbox
            ],
            "categories": [{"id": 1, "name": "aircraft"}],
        }

        json_file = os.path.join(tmp_dataset_dir, "coco.json")
        output_dir = os.path.join(tmp_dataset_dir, "output")

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(coco_data, f)

        stats = DataConverter.coco_to_yolo(json_file, output_dir)

        assert stats["total"] == 1
        assert stats["converted"] == 1  # 文件被转换，但无效目标被跳过

        # 验证输出文件为空
        output_file = os.path.join(output_dir, "test.txt")
        with open(output_file, "r", encoding="utf-8") as f:
            content = f.read()
        assert content.strip() == ""


class TestLabelMetotoYOLO:
    """LabelMe JSON → YOLO TXT 转换测试"""

    def test_labelme_to_yolo_basic(self, tmp_dataset_dir, sample_labelme_json):
        """测试基本的 LabelMe 转换功能"""
        # 准备测试数据
        json_dir = os.path.join(tmp_dataset_dir, "json")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        os.makedirs(json_dir)

        json_file = os.path.join(json_dir, "test_image.json")
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(sample_labelme_json, f)

        # 执行转换
        class_mapping = {"aircraft": 0, "oiltank": 1}
        stats = DataConverter.labelme_to_yolo(json_dir, output_dir, class_mapping)

        # 验证结果
        assert stats["total"] == 1
        assert stats["converted"] == 1
        assert stats["skipped"] == 0

        # 验证输出文件
        output_file = os.path.join(output_dir, "test_image.txt")
        assert os.path.exists(output_file)

        # 验证标注内容
        with open(output_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) == 2  # 两个目标

    def test_labelme_to_yolo_non_rectangle(self, tmp_dataset_dir):
        """测试非矩形标注的处理"""
        labelme_data = {
            "imagePath": "test.jpg",
            "imageWidth": 800,
            "imageHeight": 600,
            "shapes": [
                {
                    "label": "aircraft",
                    "shape_type": "polygon",  # 非矩形
                    "points": [[100, 100], [200, 100], [200, 200]],
                }
            ],
        }

        json_dir = os.path.join(tmp_dataset_dir, "json")
        output_dir = os.path.join(tmp_dataset_dir, "output")
        os.makedirs(json_dir)

        json_file = os.path.join(json_dir, "test.json")
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(labelme_data, f)

        class_mapping = {"aircraft": 0}
        stats = DataConverter.labelme_to_yolo(json_dir, output_dir, class_mapping)

        assert stats["total"] == 1
        assert stats["converted"] == 1  # 文件被转换，但非矩形被跳过

        # 验证输出文件为空
        output_file = os.path.join(output_dir, "test.txt")
        with open(output_file, "r", encoding="utf-8") as f:
            content = f.read()
        assert content.strip() == ""
