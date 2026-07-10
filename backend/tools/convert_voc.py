"""
VOC XML → YOLO TXT 数据集格式转换脚本

功能：
    1. 检查原始数据集中图片与XML标注文件的匹配度，删除不匹配的文件
    2. 将VOC格式的XML标注文件转换为YOLO格式的TXT标注文件
    3. 按8:1:1比例划分训练集/验证集/测试集
    4. 生成YOLO训练所需的data.yaml配置文件

使用方式：
    cd rsod-agent-platform/backend
    python tools/convert_voc.py

处理流程：
    raw/images + raw/annotations → temp_labels → yolo_dataset/
                                           ├── images/{train,val,test}/
                                           ├── labels/{train,val,test}/
                                           └── data.yaml

数据集：RSOD（Remote Sensing Object Detection）
类别：aircraft, oiltank, overpass, playground
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET

# 项目根目录路径（tools/convert_voc.py → rsod-agent-platform/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 原始数据目录配置
RAW_IMAGE_DIR = os.path.join(PROJECT_ROOT, "datasets/rsod/raw/images")
RAW_ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "datasets/rsod/raw/annotations")

# YOLO格式输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "datasets/rsod/yolo_dataset")

# 数据集类别配置
CLASS_NAMES = ["aircraft", "oiltank", "overpass", "playground"]
CLASS_MAPPING = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# 支持的图片扩展名
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def voc_to_yolo(xml_dir: str, output_dir: str, class_mapping: dict) -> dict:
    """
    将VOC格式的XML标注文件批量转换为YOLO格式的TXT标注文件

    参数：
        xml_dir: VOC XML标注文件所在目录
        output_dir: YOLO TXT标注文件输出目录
        class_mapping: 类别名称到数字ID的映射字典

    返回：
        转换统计信息字典 {"total": 总数, "converted": 成功数, "skipped": 跳过数}

    YOLO标注格式（每行一个目标）：
        class_id x_center y_center width height
        其中坐标为归一化值（0~1）

    VOC标注格式（XML中的bndbox）：
        <xmin> <ymin> <xmax> <ymax>
        其中坐标为像素值

    转换公式：
        x_center = (xmin + xmax) / 2.0 / image_width
        y_center = (ymin + ymax) / 2.0 / image_height
        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height
    """
    # 创建输出目录（如果已存在则跳过）
    os.makedirs(output_dir, exist_ok=True)

    # 初始化统计信息
    stats = {"total": 0, "converted": 0, "skipped": 0}

    # 获取所有XML文件
    xml_files = [f for f in os.listdir(xml_dir) if f.lower().endswith(".xml")]
    if not xml_files:
        print("  警告: 目录下未找到 .xml 文件")
        return stats

    # 遍历处理每个XML文件
    for xml_file in xml_files:
        stats["total"] += 1
        xml_path = os.path.join(xml_dir, xml_file)

        try:
            # 解析XML文件
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # 获取图片尺寸信息
            size = root.find("size")
            if size is None:
                stats["skipped"] += 1
                continue

            width_elem = size.find("width")
            height_elem = size.find("height")
            if width_elem is None or height_elem is None:
                stats["skipped"] += 1
                continue

            if width_elem.text is None or height_elem.text is None:
                stats["skipped"] += 1
                continue

            img_width = int(width_elem.text)
            img_height = int(height_elem.text)

            # 检查尺寸有效性
            if img_width <= 0 or img_height <= 0:
                stats["skipped"] += 1
                continue

            # 解析所有目标对象
            yolo_lines = []
            for obj in root.findall("object"):
                # 获取类别名称
                name_elem = obj.find("name")
                if name_elem is None or name_elem.text is None:
                    continue

                class_name = name_elem.text.strip()
                if class_name not in class_mapping:
                    continue

                class_id = class_mapping[class_name]

                # 获取边界框坐标
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue

                xmin_elem = bbox.find("xmin")
                ymin_elem = bbox.find("ymin")
                xmax_elem = bbox.find("xmax")
                ymax_elem = bbox.find("ymax")

                # 检查边界框元素是否完整
                if (
                    xmin_elem is None
                    or ymin_elem is None
                    or xmax_elem is None
                    or ymax_elem is None
                ):
                    continue

                # 检查边界框文本是否完整
                if (
                    xmin_elem.text is None
                    or ymin_elem.text is None
                    or xmax_elem.text is None
                    or ymax_elem.text is None
                ):
                    continue

                # 将坐标转换为浮点型
                xmin = float(xmin_elem.text)
                ymin = float(ymin_elem.text)
                xmax = float(xmax_elem.text)
                ymax = float(ymax_elem.text)

                # 边界值裁剪：确保坐标不超出图像范围
                # 处理截断目标（truncated=1）的越界坐标
                xmin = max(0, min(xmin, img_width))
                ymin = max(0, min(ymin, img_height))
                xmax = max(0, min(xmax, img_width))
                ymax = max(0, min(ymax, img_height))

                # 过滤无效框（宽或高为0）
                if xmax <= xmin or ymax <= ymin:
                    continue

                # 像素坐标 → YOLO归一化坐标
                x_center = (xmin + xmax) / 2.0 / img_width
                y_center = (ymin + ymax) / 2.0 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height

                yolo_lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} "
                    f"{width:.6f} {height:.6f}"
                )

            # 保存YOLO标注文件
            txt_file = os.path.join(output_dir, f"{os.path.splitext(xml_file)[0]}.txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

            stats["converted"] += 1

        except ET.ParseError as e:
            print(f"  错误: XML解析失败 {xml_file}: {e}")
            stats["skipped"] += 1
        except Exception as e:
            print(f"  错误: 转换失败 {xml_file}: {e}")
            stats["skipped"] += 1

    return stats


def check_image_label_match(image_dir: str, label_dir: str) -> dict:
    """
    检查图片与标注文件的匹配度

    参数：
        image_dir: 图片目录
        label_dir: 标注文件目录（XML或TXT）

    返回：
        匹配统计字典 {
            "total_images": 总图片数,
            "matched": 匹配数,
            "unmatched_images": 缺少标注的图片列表,
            "unmatched_labels": 缺少图片的标注列表
        }
    """
    # 获取所有图片文件（去除扩展名）
    image_files = set()
    for f in os.listdir(image_dir):
        ext = os.path.splitext(f)[1].lower()
        if ext in IMAGE_EXTS:
            image_files.add(os.path.splitext(f)[0])

    # 获取所有标注文件（XML或TXT）
    label_files = set()
    for f in os.listdir(label_dir):
        if f.lower().endswith(".xml") or f.lower().endswith(".txt"):
            label_files.add(os.path.splitext(f)[0])

    # 计算匹配情况
    matched = image_files & label_files
    unmatched_images = image_files - label_files
    unmatched_labels = label_files - image_files

    return {
        "total_images": len(image_files),
        "matched": len(matched),
        "unmatched_images": list(unmatched_images),
        "unmatched_labels": list(unmatched_labels),
    }


def split_dataset(image_dir: str, label_dir: str, output_dir: str, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    将数据集划分为训练集、验证集和测试集

    参数：
        image_dir: 图片目录
        label_dir: 标注文件目录
        output_dir: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    # 创建输出目录结构
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

    # 获取所有图片文件
    image_files = [f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    
    # 随机打乱
    random.seed(42)  # 固定随机种子以保证可重复性
    random.shuffle(image_files)

    # 计算划分点
    total = len(image_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    # 划分数据集
    splits = {
        "train": image_files[:train_end],
        "val": image_files[train_end:val_end],
        "test": image_files[val_end:],
    }

    # 复制文件到对应目录
    for split_name, split_files in splits.items():
        for img_file in split_files:
            # 复制图片
            src_img = os.path.join(image_dir, img_file)
            dst_img = os.path.join(output_dir, "images", split_name, img_file)
            shutil.copy2(src_img, dst_img)

            # 复制标注文件
            label_file = os.path.join(label_dir, os.path.splitext(img_file)[0] + ".txt")
            if os.path.exists(label_file):
                dst_label = os.path.join(output_dir, "labels", split_name, os.path.splitext(img_file)[0] + ".txt")
                shutil.copy2(label_file, dst_label)

    # 生成data.yaml配置文件
    data_yaml = {
        "path": output_dir,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }

    import yaml
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)

    return {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
    }


def main():
    """主函数：执行完整的数据集转换流程"""
    print("=" * 60)
    print("VOC XML → YOLO TXT 数据集转换工具")
    print("=" * 60)

    # 检查原始数据目录是否存在
    if not os.path.exists(RAW_IMAGE_DIR):
        print(f"错误: 原始图片目录不存在: {RAW_IMAGE_DIR}")
        return

    if not os.path.exists(RAW_ANNOTATION_DIR):
        print(f"错误: 原始标注目录不存在: {RAW_ANNOTATION_DIR}")
        return

    # 步骤1: 检查图片与标注文件的匹配度
    print("\n[步骤1] 检查图片与标注文件匹配度...")
    match_stats = check_image_label_match(RAW_IMAGE_DIR, RAW_ANNOTATION_DIR)
    print(f"  总图片数: {match_stats['total_images']}")
    print(f"  匹配数: {match_stats['matched']}")
    print(f"  缺少标注的图片: {len(match_stats['unmatched_images'])}")
    print(f"  缺少图片的标注: {len(match_stats['unmatched_labels'])}")

    if match_stats["unmatched_images"]:
        print(f"  警告: 以下图片缺少标注文件:")
        for img in match_stats["unmatched_images"][:5]:  # 只显示前5个
            print(f"    - {img}")
        if len(match_stats["unmatched_images"]) > 5:
            print(f"    ... 还有 {len(match_stats['unmatched_images']) - 5} 个")

    # 步骤2: 转换VOC XML为YOLO TXT（临时目录）
    print("\n[步骤2] 转换VOC XML标注为YOLO TXT格式...")
    temp_label_dir = os.path.join(PROJECT_ROOT, "datasets/rsod/temp_labels")
    os.makedirs(temp_label_dir, exist_ok=True)
    
    convert_stats = voc_to_yolo(RAW_ANNOTATION_DIR, temp_label_dir, CLASS_MAPPING)
    print(f"  总计: {convert_stats['total']}")
    print(f"  成功转换: {convert_stats['converted']}")
    print(f"  跳过: {convert_stats['skipped']}")

    # 步骤3: 划分数据集并生成data.yaml
    print("\n[步骤3] 划分数据集（训练集:验证集:测试集 = 8:1:1）...")
    split_stats = split_dataset(RAW_IMAGE_DIR, temp_label_dir, OUTPUT_DIR)
    print(f"  训练集: {split_stats['train']} 张图片")
    print(f"  验证集: {split_stats['val']} 张图片")
    print(f"  测试集: {split_stats['test']} 张图片")

    # 步骤4: 清理临时文件
    print("\n[步骤4] 清理临时文件...")
    if os.path.exists(temp_label_dir):
        shutil.rmtree(temp_label_dir)
        print(f"  已删除临时目录: {temp_label_dir}")

    print("\n" + "=" * 60)
    print("转换完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"配置文件: {os.path.join(OUTPUT_DIR, 'data.yaml')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
