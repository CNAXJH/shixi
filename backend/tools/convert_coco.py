"""
COCO JSON → YOLO TXT 数据集格式转换脚本

功能：
    1. 解析 COCO JSON 标注文件
    2. 将 COCO 格式转换为 YOLO TXT 格式
    3. 按类别映射生成标注文件

使用方式：
    cd rsod-agent-platform/backend
    python tools/convert_coco.py --json datasets/coco/annotations.json --output datasets/coco/yolo_dataset

COCO 标注格式：
    {
        "images": [{"id": 1, "file_name": "img.jpg", "width": 800, "height": 600}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h]}],
        "categories": [{"id": 1, "name": "class_name"}]
    }

YOLO 标注格式：
    class_id x_center y_center width height (归一化坐标)
"""

import argparse
import json
import os
import shutil
from pathlib import Path


def coco_to_yolo(json_file: str, output_dir: str, class_mapping: dict = None) -> dict:
    """
    将 COCO JSON 格式转换为 YOLO TXT 格式

    参数：
        json_file: COCO JSON 文件路径
        output_dir: 输出目录
        class_mapping: 类别映射字典 {category_id: class_id}

    返回：
        转换统计信息
    """
    os.makedirs(output_dir, exist_ok=True)

    stats = {"total": 0, "converted": 0, "skipped": 0}

    # 读取 COCO JSON
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)
    except Exception as e:
        print(f"错误: 读取 JSON 文件失败: {e}")
        return stats

    # 构建 image_id -> image_info 映射
    images = {img["id"]: img for img in coco_data.get("images", [])}

    # 构建 category_id -> class_id 映射
    if class_mapping is None:
        categories = coco_data.get("categories", [])
        class_mapping = {cat["id"]: idx for idx, cat in enumerate(categories)}

    # 按 image_id 分组标注
    annotations_by_image = {}
    for ann in coco_data.get("annotations", []):
        img_id = ann["image_id"]
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    stats["total"] = len(images)

    # 转换每张图像
    for img_id, img_info in images.items():
        try:
            img_width = img_info.get("width")
            img_height = img_info.get("height")
            file_name = img_info.get("file_name")

            if not img_width or not img_height or not file_name:
                stats["skipped"] += 1
                continue

            # 获取该图像的所有标注
            annotations = annotations_by_image.get(img_id, [])
            yolo_lines = []

            for ann in annotations:
                category_id = ann.get("category_id")
                if category_id not in class_mapping:
                    continue

                class_id = class_mapping[category_id]
                bbox = ann.get("bbox", [])

                if len(bbox) != 4:
                    continue

                # COCO bbox: [x_min, y_min, width, height]
                x_min, y_min, w, h = bbox

                # 转换为 YOLO 格式
                x_center = (x_min + w / 2) / img_width
                y_center = (y_min + h / 2) / img_height
                width = w / img_width
                height = h / img_height

                # 边界检查
                if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                    continue
                if not (0 <= width <= 1 and 0 <= height <= 1):
                    continue

                yolo_lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} "
                    f"{width:.6f} {height:.6f}"
                )

            # 保存 YOLO 标注文件
            stem = Path(file_name).stem
            txt_file = os.path.join(output_dir, f"{stem}.txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

            stats["converted"] += 1

        except Exception as e:
            print(f"错误: 转换图像 {img_id} 失败: {e}")
            stats["skipped"] += 1

    return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="COCO JSON → YOLO TXT 转换工具")
    parser.add_argument("--json", "-j", required=True, help="COCO JSON 文件路径")
    parser.add_argument("--output", "-o", required=True, help="输出目录")
    parser.add_argument("--copy-images", action="store_true", help="同时复制图像文件")
    parser.add_argument("--image-dir", help="图像源目录（配合 --copy-images 使用）")

    args = parser.parse_args()

    print("=" * 60)
    print("COCO JSON → YOLO TXT 转换工具")
    print("=" * 60)

    if not os.path.exists(args.json):
        print(f"错误: JSON 文件不存在: {args.json}")
        return

    # 执行转换
    print(f"\n转换中: {args.json} → {args.output}")
    stats = coco_to_yolo(args.json, args.output)

    print(f"\n转换完成:")
    print(f"  总计: {stats['total']}")
    print(f"  成功: {stats['converted']}")
    print(f"  跳过: {stats['skipped']}")

    # 复制图像文件
    if args.copy_images and args.image_dir:
        print(f"\n复制图像文件...")
        img_output = os.path.join(args.output, "images")
        os.makedirs(img_output, exist_ok=True)

        if os.path.exists(args.image_dir):
            for f in os.listdir(args.image_dir):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    src = os.path.join(args.image_dir, f)
                    dst = os.path.join(img_output, f)
                    shutil.copy2(src, dst)
            print(f"  已复制到: {img_output}")

    print("=" * 60)


if __name__ == "__main__":
    main()
