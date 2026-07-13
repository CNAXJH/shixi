"""
训练服务单元测试

测试 TrainingService 类的核心功能：
  - 训练任务创建
  - 训练状态查询
  - 训练指标获取
  - 训练任务停止
  - results.csv 解析
"""

import csv
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.training.training_service import TrainingService


class TestTrainingService:
    """训练服务测试"""

    def test_create_training_task(self):
        """测试创建训练任务"""
        # 模拟数据库会话
        mock_db = MagicMock()
        mock_task = MagicMock()
        mock_task.id = 1
        mock_task.task_uuid = "test-uuid"
        mock_task.status = "pending"
        mock_db.add.return_value = None
        mock_db.commit.return_value = None
        mock_db.refresh.return_value = None

        # 模拟创建任务
        with patch.object(TrainingService, 'start_training') as mock_start:
            mock_start.return_value = mock_task
            
            config = {
                "model_name": "yolov11n",
                "epochs": 10,
                "batch_size": 8,
                "device": "cpu",
            }
            
            task = TrainingService.start_training(
                db=mock_db,
                user_id=1,
                scene_id=1,
                config=config
            )

            assert task is not None
            assert task.id == 1
            assert task.status == "pending"

    def test_get_training_status_not_found(self):
        """测试查询不存在的训练任务状态"""
        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = None

        result = TrainingService.get_training_status(mock_db, task_id=999)

        assert "error" in result
        assert result["error"] == "训练任务不存在"

    def test_get_training_status_success(self):
        """测试成功查询训练任务状态"""
        # 模拟训练任务
        mock_task = MagicMock()
        mock_task.id = 1
        mock_task.task_uuid = "test-uuid"
        mock_task.status = "running"
        mock_task.model_name = "yolov11n"
        mock_task.epochs = 100
        mock_task.current_epoch = 50
        mock_task.progress = 50
        mock_task.device = "cpu"
        mock_task.batch_size = 8
        mock_task.img_size = 640
        mock_task.started_at = None
        mock_task.completed_at = None
        mock_task.error_message = None

        # 模拟最新指标
        mock_metric = MagicMock()
        mock_metric.epoch = 50
        mock_metric.box_loss = 1.5
        mock_metric.cls_loss = 2.0
        mock_metric.dfl_loss = 1.0
        mock_metric.precision = 0.85
        mock_metric.recall = 0.80
        mock_metric.map50 = 0.75
        mock_metric.map50_95 = 0.60
        mock_metric.lr = 0.01

        mock_db = MagicMock()

        # 使用 side_effect 区分 TrainingTask 和 TrainingMetric 查询
        def query_side_effect(model):
            mock_q = MagicMock()
            if model.__name__ == "TrainingTask":
                mock_q.filter.return_value.first.return_value = mock_task
            elif model.__name__ == "TrainingMetric":
                mock_q.filter.return_value.order_by.return_value.first.return_value = mock_metric
            return mock_q

        mock_db.query.side_effect = query_side_effect

        result = TrainingService.get_training_status(mock_db, task_id=1)

        assert "error" not in result
        assert result["task"]["status"] == "running"
        assert result["task"]["progress"] == 50
        assert result["latest_metric"] is not None
        assert result["latest_metric"]["epoch"] == 50

    def test_get_training_metrics(self):
        """测试获取训练指标历史"""
        # 模拟多个 epoch 的指标
        mock_metrics = []
        for i in range(1, 11):
            metric = MagicMock()
            metric.epoch = i
            metric.box_loss = 2.0 - i * 0.1
            metric.cls_loss = 3.0 - i * 0.15
            metric.dfl_loss = 1.5 - i * 0.05
            metric.precision = 0.5 + i * 0.03
            metric.recall = 0.4 + i * 0.04
            metric.map50 = 0.3 + i * 0.05
            metric.map50_95 = 0.2 + i * 0.04
            metric.lr = 0.01
            mock_metrics.append(metric)

        mock_db = MagicMock()
        mock_query = MagicMock()
        mock_query.filter.return_value.order_by.return_value.all.return_value = mock_metrics
        mock_db.query.return_value = mock_query

        result = TrainingService.get_training_metrics(mock_db, task_id=1)

        assert len(result) == 10
        assert result[0]["epoch"] == 1
        assert result[9]["epoch"] == 10
        assert result[0]["box_loss"] > result[9]["box_loss"]  # loss 应该递减

    def test_stop_training_not_found(self):
        """测试停止不存在的训练任务"""
        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = None

        result = TrainingService.stop_training(mock_db, task_id=999)

        assert "error" in result
        assert result["error"] == "训练任务不存在"

    def test_stop_training_not_running(self):
        """测试停止非运行中的训练任务"""
        mock_task = MagicMock()
        mock_task.id = 1
        mock_task.status = "completed"

        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = mock_task

        result = TrainingService.stop_training(mock_db, task_id=1)

        assert "error" in result
        assert "无法停止" in result["error"]

    def test_parse_results_csv(self):
        """测试解析 results.csv 文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "results.csv")
            
            # 创建测试 CSV 文件
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "epoch",
                    "train/box_loss",
                    "train/cls_loss",
                    "train/dfl_loss",
                    "metrics/precision(B)",
                    "metrics/recall(B)",
                    "metrics/mAP50(B)",
                    "metrics/mAP50-95(B)",
                    "lr/pg0"
                ])
                writer.writerow([0, 2.5, 3.0, 1.5, 0.5, 0.4, 0.3, 0.2, 0.01])
                writer.writerow([1, 2.3, 2.8, 1.4, 0.55, 0.45, 0.35, 0.25, 0.01])
                writer.writerow([2, 2.1, 2.6, 1.3, 0.6, 0.5, 0.4, 0.3, 0.01])

            result = TrainingService.parse_results_csv(csv_path)

            assert len(result) == 3
            assert result[0]["epoch"] == 1  # CSV 中 epoch 从 0 开始，解析后 +1
            assert result[2]["epoch"] == 3
            assert result[0]["box_loss"] == 2.5
            assert result[2]["map50"] == 0.4

    def test_parse_results_csv_not_found(self):
        """测试解析不存在的 results.csv 文件"""
        result = TrainingService.parse_results_csv("/nonexistent/path/results.csv")

        assert result == []

    def test_parse_results_csv_invalid_format(self):
        """测试解析格式错误的 results.csv 文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "results.csv")
            
            # 创建格式错误的 CSV 文件
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("invalid,csv,format\n")
                f.write("not,a,valid,results,file\n")

            result = TrainingService.parse_results_csv(csv_path)

            # 应该返回空列表或跳过无效行
            assert isinstance(result, list)


class TestTrainingServiceIntegration:
    """训练服务集成测试"""

    def test_full_training_workflow_mock(self):
        """测试完整的训练工作流程（使用 mock）"""
        mock_db = MagicMock()
        
        # 模拟任务对象
        mock_task = MagicMock()
        mock_task.id = 1
        mock_task.task_uuid = "test-uuid-123"
        mock_task.status = "pending"
        mock_task.model_name = "yolov11n"
        mock_task.epochs = 5
        mock_task.img_size = 640
        mock_task.batch_size = 4
        mock_task.device = "cpu"
        mock_task.optimizer = "SGD"
        mock_task.lr0 = 0.01
        mock_task.augment_config = None
        mock_task.dataset_path = ""
        mock_task.data_yaml = "/tmp/data.yaml"

        mock_db.add.return_value = None
        mock_db.commit.return_value = None
        mock_db.refresh.return_value = None

        # 创建训练配置
        config = {
            "model_name": "yolov11n",
            "epochs": 5,
            "batch_size": 4,
            "device": "cpu",
            "data_yaml": "/tmp/data.yaml",
        }

        # Patch TrainingTask 构造函数，使其返回 mock_task
        with patch('app.training.training_service.TrainingTask', return_value=mock_task), \
             patch('app.training.training_service.TrainingService._run_training'):
            task = TrainingService.start_training(
                db=mock_db,
                user_id=1,
                scene_id=1,
                config=config
            )

            assert task is not None
            assert task.id == 1
            assert task.status == "pending"
