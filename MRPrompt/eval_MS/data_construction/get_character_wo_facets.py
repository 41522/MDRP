#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import argparse
import sys

def remove_scene_facets(input_path, output_path, overwrite=False):
    if not os.path.isfile(input_path):
        print(f"❌ 输入文件不存在：{input_path}")
        sys.exit(1)

    if os.path.exists(output_path) and not overwrite:
        print(f"❌ 输出文件已存在：{output_path}（若要覆盖请加 --overwrite）")
        sys.exit(1)

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    new_data = {}
    count_deleted = 0
    for key, info in data.items():
        # 复制对象以免修改原结构
        new_info = dict(info) if isinstance(info, dict) else info

        if isinstance(new_info, dict):
            personality = new_info.get("Personality")
            if isinstance(personality, dict) and "scene_facets" in personality:
                # 真正删除键
                del new_info["Personality"]["scene_facets"]
                count_deleted += 1

        new_data[key] = new_info

    # 确保输出目录存在
    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 处理完成：共 {len(new_data)} 个角色，删除了 {count_deleted} 个 scene_facets 键")
    print(f"📁 输出文件：{output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从角色配置中删除 Personality.scene_facets 字段（整个键被移除）")
    parser.add_argument("--input", "-i", required=True, help="输入文件路径（例如 character_profiles_zh.json）")
    parser.add_argument("--output", "-o", required=True, help="输出文件路径（例如 character_profiles_zh_wo_facets.json）")
    parser.add_argument("--overwrite", action="store_true", help="若输出文件存在则覆盖")
    args = parser.parse_args()

    remove_scene_facets(args.input, args.output, overwrite=args.overwrite)
