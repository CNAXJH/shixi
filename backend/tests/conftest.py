"""
pytest 全局 fixtures

提供测试中常用的 fixtures：
  - client: FastAPI 测试客户端（使用 SQLite 内存数据库）
  - tmp_dataset_dir: 临时数据集目录
  - sample_voc_xml: 示例 VOC XML 文件
  - sample_coco_json: 示例 COCO JSON 文件
  - sample_labelme_json: 示例 LabelMe JSON 文件
  - sample_yolo_labels: 示例 YOLO 标注文件
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.session import Base, get_db
from app.entity import db_models  # 导入所有模型以创建表
from main import app


# 创建测试专用的 SQLite 内存数据库
TEST_DATABASE_URL = "sqlite:///./test.db"
test_engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    """测试专用的数据库会话生成器"""
    try:
        db = TestSessionLocal()
        yield db
    finally:
        db.close()


# 覆盖 FastAPI 应用的 get_db 依赖
app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_database():
    """每个测试前创建表，测试后删除表"""
    # 创建所有表
    Base.metadata.create_all(bind=test_engine)
    yield
    # 删除所有表
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def client():
    """FastAPI 测试客户端"""
    # Mock MinIO 初始化，避免测试时依赖外部服务
    with patch('main.init_minio'):
        with TestClient(app) as c:
            yield c


@pytest.fixture
def tmp_dataset_dir():
    """创建临时数据集目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_voc_xml():
    """示例 VOC XML 标注文件内容"""
    return """<?xml version="1.0" encoding="utf-8"?>
<annotation>
    <filename>test_image.jpg</filename>
    <size>
        <width>800</width>
        <height>600</height>
        <depth>3</depth>
    </size>
    <object>
        <name>aircraft</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>100</ymin>
            <xmax>300</xmax>
            <ymax>300</ymax>
        </bndbox>
    </object>
    <object>
        <name>oiltank</name>
        <bndbox>
            <xmin>400</xmin>
            <ymin>200</ymin>
            <xmax>600</xmax>
            <ymax>400</ymax>
        </bndbox>
    </object>
</annotation>
"""


@pytest.fixture
def sample_coco_json():
    """示例 COCO JSON 标注数据"""
    return {
        "images": [
            {"id": 1, "file_name": "test_image.jpg", "width": 800, "height": 600}
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100, 100, 200, 200],  # [x_min, y_min, width, height]
                "area": 40000,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [400, 200, 200, 200],
                "area": 40000,
            },
        ],
        "categories": [
            {"id": 1, "name": "aircraft"},
            {"id": 2, "name": "oiltank"},
        ],
    }


@pytest.fixture
def sample_labelme_json():
    """示例 LabelMe JSON 标注数据"""
    return {
        "version": "5.0.0",
        "imagePath": "test_image.jpg",
        "imageWidth": 800,
        "imageHeight": 600,
        "shapes": [
            {
                "label": "aircraft",
                "shape_type": "rectangle",
                "points": [[100, 100], [300, 300]],
            },
            {
                "label": "oiltank",
                "shape_type": "rectangle",
                "points": [[400, 200], [600, 400]],
            },
        ],
    }


@pytest.fixture
def sample_yolo_labels():
    """示例 YOLO 标注内容"""
    return """0 0.250000 0.333333 0.250000 0.333333
1 0.625000 0.500000 0.250000 0.333333
"""


@pytest.fixture
def sample_data_yaml():
    """示例 data.yaml 内容"""
    return {
        "path": "/tmp/dataset",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": ["aircraft", "oiltank"],
    }
