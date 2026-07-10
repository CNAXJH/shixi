"""
YOLO 标注可视化工具

功能：
    1. 随机抽样可视化标注结果
    2. 单张图像标注查看
    3. 网格概览模式（多张图像同时展示）

使用方式：
    cd rsod-agent-platform/backend
    
    # 随机抽样 5 张图像
    python tools/visualize_annotations.py --dataset datasets/rsod/yolo_dataset --mode sample --num 5
    
    # 查看单张图像
    python tools/visualize_annotations.py --dataset datasets/rsod/yolo_dataset --mode single --image img_001.jpg
    
    # 网格概览（9 张图像）
    python tools/visualize_annotations.py --dataset datasets/rsod/yolo_dataset --mode grid --num 9
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import yaml


def load_class_names(dataset_dir: str) -> list:
    """从 data.yaml 加载类别名称"""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"data.yaml 不存在：{yaml_path}")
    
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    return data.get("names", [])


def draw_yolo_annotations(image: Path, label_file: Path, class_names: list) -> any:
    """
    在图像上绘制 YOLO 标注
    
    Args:
        image: 图像文件路径
        label_file: 标注文件路径
        class_names: 类别名称列表
    
    Returns:
        绘制了标注的图像
    """
    img = cv2.imread(str(image))
    if img is None:
        raise ValueError(f"无法读取图像：{image}")
    
    h, w = img.shape[:2]
    
    if not label_file.exists():
        return img
    
    # 生成随机颜色（每个类别一个颜色）
    random.seed(42)
    colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) 
              for _ in range(len(class_names))]
    
    with open(label_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        if len(parts) != 5:
            continue
        
        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])
        
        # YOLO 归一化坐标 → 像素坐标
        x1 = int((x_center - width / 2) * w)
        y1 = int((y_center - height / 2) * h)
        x2 = int((x_center + width / 2) * w)
        y2 = int((y_center + height / 2) * h)
        
        # 绘制边界框
        color = colors[class_id] if class_id < len(colors) else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # 绘制类别标签
        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
        label = f"{class_name}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        
        cv2.rectangle(img, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img


def visualize_sample(dataset_dir: str, num_samples: int = 5):
    """随机抽样可视化"""
    print(f"\n随机抽样 {num_samples} 张图像...")
    
    class_names = load_class_names(dataset_dir)
    img_dir = Path(dataset_dir) / "images" / "train"
    lbl_dir = Path(dataset_dir) / "labels" / "train"
    
    if not img_dir.exists():
        print(f"错误：图像目录不存在：{img_dir}")
        return
    
    image_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if not image_files:
        print("错误：未找到任何图像文件")
        return
    
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    for img_file in samples:
        label_file = lbl_dir / f"{img_file.stem}.txt"
        
        print(f"\n处理：{img_file.name}")
        img = draw_yolo_annotations(img_file, label_file, class_names)
        
        # 保存可视化结果
        output_dir = Path(dataset_dir) / "visualizations"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"vis_{img_file.name}"
        cv2.imwrite(str(output_path), img)
        print(f"  ✓ 已保存：{output_path}")


def visualize_single(dataset_dir: str, image_name: str):
    """单张图像可视化"""
    print(f"\n单张图像可视化：{image_name}")
    
    class_names = load_class_names(dataset_dir)
    
    # 尝试在 train 和 val 中查找
    for split in ["train", "val", "test"]:
        img_path = Path(dataset_dir) / "images" / split / image_name
        if img_path.exists():
            lbl_path = Path(dataset_dir) / "labels" / split / f"{Path(image_name).stem}.txt"
            
            print(f"找到图像：{img_path}")
            print(f"标注文件：{lbl_path}")
            
            img = draw_yolo_annotations(img_path, lbl_path, class_names)
            
            output_dir = Path(dataset_dir) / "visualizations"
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / f"vis_{image_name}"
            cv2.imwrite(str(output_path), img)
            print(f"✓ 已保存：{output_path}")
            return
    
    print(f"错误：未找到图像：{image_name}")


def visualize_grid(dataset_dir: str, num_images: int = 9):
    """网格概览可视化"""
    print(f"\n网格概览：{num_images} 张图像")
    
    class_names = load_class_names(dataset_dir)
    img_dir = Path(dataset_dir) / "images" / "train"
    lbl_dir = Path(dataset_dir) / "labels" / "train"
    
    if not img_dir.exists():
        print(f"错误：图像目录不存在：{img_dir}")
        return
    
    image_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if not image_files:
        print("错误：未找到任何图像文件")
        return
    
    samples = random.sample(image_files, min(num_images, len(image_files)))
    
    # 计算网格布局
    cols = int(num_images ** 0.5)
    rows = (num_images + cols - 1) // cols
    
    # 创建画布
    cell_size = 300
    canvas = None
    
    for idx, img_file in enumerate(samples):
        label_file = lbl_dir / f"{img_file.stem}.txt"
        img = draw_yolo_annotations(img_file, label_file, class_names)
        
        # 缩放到统一尺寸
        img = cv2.resize(img, (cell_size, cell_size))
        
        row = idx // cols
        col = idx % cols
        
        if canvas is None:
            canvas = np.zeros((rows * cell_size, cols * cell_size, 3), dtype=np.uint8)
        
        y1 = row * cell_size
        y2 = y1 + cell_size
        x1 = col * cell_size
        x2 = x1 + cell_size
        
        canvas[y1:y2, x1:x2] = img
    
    if canvas is not None:
        output_dir = Path(dataset_dir) / "visualizations"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / "grid_overview.jpg"
        cv2.imwrite(str(output_path), canvas)
        print(f"✓ 已保存网格图：{output_path}")


def main():
    """主函数"""
    import numpy as np
    
    parser = argparse.ArgumentParser(description="YOLO 标注可视化工具")
    parser.add_argument("--dataset", "-d", required=True, help="数据集根目录")
    parser.add_argument("--mode", "-m", choices=["sample", "single", "grid"], 
                       default="sample", help="可视化模式")
    parser.add_argument("--num", "-n", type=int, default=5, help="抽样数量")
    parser.add_argument("--image", "-i", type=str, help="单张图像文件名（single 模式）")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLO 标注可视化工具")
    print("=" * 60)
    
    if not os.path.exists(args.dataset):
        print(f"错误：数据集目录不存在：{args.dataset}")
        return
    
    if args.mode == "sample":
        visualize_sample(args.dataset, args.num)
    elif args.mode == "single":
        if not args.image:
            print("错误：single 模式需要指定 --image 参数")
            return
        visualize_single(args.dataset, args.image)
    elif args.mode == "grid":
        visualize_grid(args.dataset, args.num)
    
    print("\n" + "=" * 60)
    print("可视化完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
