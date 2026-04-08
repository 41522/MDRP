import os
import json
import argparse
from tqdm import tqdm


def load_jsonl(path):
    """按行读取 jsonl 文件，返回 list"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(path, data):
    """按行保存 jsonl 文件"""
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def filter_and_order(data_full, id_list):
    """按照 id_list 的顺序，从 data_full 过滤并排序"""
    data_map = {item["id"]: item for item in data_full}
    ordered = []

    for _id in id_list:
        if _id in data_map:
            ordered.append(data_map[_id])
        else:
            print(f"[WARN] id {_id} not found in model outputs")

    return ordered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", required=True,
                        help="语言，如 en 或 zh")
    args = parser.parse_args()

    language = args.language

    # ============================
    # 1. 读取 origin 数据
    # ============================
    origin_path = f"new_datasets/data/eval/eval_{language}.jsonl"
    print(f"[INFO] Loading origin data: {origin_path}")
    data1 = load_jsonl(origin_path)

    # 把 data1 转为 {id: item} 结构（方便后续查找）
    data1_map = {item["id"]: item for item in data1}

    # ============================
    # 2. 处理 eval_MA
    # ============================

    scbm_eval_path = f"eval_MA/data/eval/old_eval/eval_{language}_virtual.jsonl"
    print(f"[INFO] Loading old MA eval: {scbm_eval_path}")
    data2 = load_jsonl(scbm_eval_path)

    data2_ids = [item["id"] for item in data2]

    data2_prime = filter_and_order(data1, data2_ids)
    scbm_out_path = f"eval_MA/data/eval/eval_{language}.jsonl"

    save_jsonl(scbm_out_path, data2_prime)
    print(f"[INFO] Saved MA results → {scbm_out_path}")


    print("All distributions completed!\n")


if __name__ == "__main__":
    main()
