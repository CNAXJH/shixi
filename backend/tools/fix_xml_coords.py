"""
VOC XML 标注修复工具

功能：
    1. 修复超出图像范围的坐标
    2. 修复无效的边界框
    3. 修复缺失的标签
    4. 生成修复报告

使用方式：
    cd rsod-agent-platform/backend
    python tools/fix_xml_coords.py --xml_dir datasets/rsod/raw/annotations
"""

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def fix_voc_xml(xml_dir: str) -> dict:
    """
    修复 VOC XML 标注文件
    
    Args:
        xml_dir: XML 文件目录
    
    Returns:
        修复统计信息
    """
    stats = {
        "total_files": 0,
        "fixed_files": 0,
        "total_objects": 0,
        "fixed_objects": 0,
        "removed_objects": 0,
    }
    
    xml_files = list(Path(xml_dir).glob("*.xml"))
    stats["total_files"] = len(xml_files)
    
    print(f"\n处理 {len(xml_files)} 个 XML 文件")
    
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # 获取图像尺寸
            size = root.find("size")
            if size is None:
                print(f"  ⚠ {xml_file.name} 缺少 <size> 标签，跳过")
                continue
            
            width_elem = size.find("width")
            height_elem = size.find("height")
            
            if width_elem is None or height_elem is None:
                print(f"  ⚠ {xml_file.name} 缺少 width 或 height，跳过")
                continue
            
            img_width = int(width_elem.text)
            img_height = int(height_elem.text)
            
            file_fixed = False
            
            # 遍历所有目标
            for obj in root.findall("object"):
                stats["total_objects"] += 1
                
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue
                
                xmin_elem = bbox.find("xmin")
                ymin_elem = bbox.find("ymin")
                xmax_elem = bbox.find("xmax")
                ymax_elem = bbox.find("ymax")
                
                if any(elem is None for elem in [xmin_elem, ymin_elem, xmax_elem, ymax_elem]):
                    print(f"  ⚠ {xml_file.name} 目标缺少坐标，已移除")
                    root.remove(obj)
                    stats["removed_objects"] += 1
                    file_fixed = True
                    continue
                
                try:
                    xmin = float(xmin_elem.text)
                    ymin = float(ymin_elem.text)
                    xmax = float(xmax_elem.text)
                    ymax = float(ymax_elem.text)
                    
                    needs_fix = False
                    
                    # 修复超出范围的坐标
                    if xmin < 0 or xmin > img_width:
                        xmin = max(0, min(xmin, img_width))
                        needs_fix = True
                    
                    if ymin < 0 or ymin > img_height:
                        ymin = max(0, min(ymin, img_height))
                        needs_fix = True
                    
                    if xmax < 0 or xmax > img_width:
                        xmax = max(0, min(xmax, img_width))
                        needs_fix = True
                    
                    if ymax < 0 or ymax > img_height:
                        ymax = max(0, min(ymax, img_height))
                        needs_fix = True
                    
                    # 检查无效框
                    if xmax <= xmin or ymax <= ymin:
                        print(f"  ⚠ {xml_file.name} 无效框，已移除")
                        root.remove(obj)
                        stats["removed_objects"] += 1
                        file_fixed = True
                        continue
                    
                    if needs_fix:
                        print(f"  ✓ {xml_file.name} 坐标已修复")
                        xmin_elem.text = str(int(xmin))
                        ymin_elem.text = str(int(ymin))
                        xmax_elem.text = str(int(xmax))
                        ymax_elem.text = str(int(ymax))
                        stats["fixed_objects"] += 1
                        file_fixed = True
                        
                except ValueError:
                    print(f"  ⚠ {xml_file.name} 坐标数值错误，已移除")
                    root.remove(obj)
                    stats["removed_objects"] += 1
                    file_fixed = True
            
            # 写回修复后的文件
            if file_fixed:
                tree.write(xml_file, encoding="utf-8", xml_declaration=True)
                stats["fixed_files"] += 1
                
        except ET.ParseError as e:
            print(f"  ❌ {xml_file.name} XML 解析失败：{e}")
        except Exception as e:
            print(f"  ❌ {xml_file.name} 处理失败：{e}")
    
    return stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="VOC XML 标注修复工具")
    parser.add_argument("--xml_dir", "-x", required=True, help="XML 文件目录")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VOC XML 标注修复工具")
    print("=" * 60)
    
    if not os.path.exists(args.xml_dir):
        print(f"错误：目录不存在：{args.xml_dir}")
        return
    
    stats = fix_voc_xml(args.xml_dir)
    
    print("\n" + "=" * 60)
    print("修复统计：")
    print(f"  总文件数：{stats['total_files']}")
    print(f"  修复文件数：{stats['fixed_files']}")
    print(f"  总目标数：{stats['total_objects']}")
    print(f"  修复目标数：{stats['fixed_objects']}")
    print(f"  移除目标数：{stats['removed_objects']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
