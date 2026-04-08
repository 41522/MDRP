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
    parser.add_argument("--model_generation", required=True,
                        help="模型名称，如 gpt-5 或 qwen3-max")
    parser.add_argument("--language", required=True,
                        help="语言，如 en 或 zh")
    args = parser.parse_args()

    model = args.model_generation
    language = args.language

    # ============================
    # 1. 读取 origin 数据
    # ============================
    origin_path = f"new_datasets/results/{model}/generation_{language}.jsonl"
    print(f"[INFO] Loading origin data: {origin_path}")
    data1 = load_jsonl(origin_path)

    # 把 data1 转为 {id: item} 结构（方便后续查找）
    data1_map = {item["id"]: item for item in data1}

    # ============================
    # 2. 处理 eval_MS
    # ============================
    scbm_dir = f"eval_MS/results/{model}"
    os.makedirs(scbm_dir, exist_ok=True)

    scbm_eval_path = f"eval_MS/data/eval/eval_{language}.jsonl"
    print(f"[INFO] Loading MS eval: {scbm_eval_path}")
    data2 = load_jsonl(scbm_eval_path)

    data2_ids = [item["id"] for item in data2]

    data2_prime = filter_and_order(data1, data2_ids)
    scbm_out_path = f"{scbm_dir}/generation_{language}.jsonl"

    save_jsonl(scbm_out_path, data2_prime)
    print(f"[INFO] Saved MS results → {scbm_out_path}")

    # ============================
    # 3. 处理 eval_MA
    # ============================
    simi_dir = f"eval_MA/results/{model}"
    os.makedirs(simi_dir, exist_ok=True)

    simi_eval_path = f"eval_MA/data/eval/eval_{language}_virtual.jsonl"
    print(f"[INFO] Loading MA eval: {simi_eval_path}")
    data3 = load_jsonl(simi_eval_path)

    data3_ids = [item["id"] for item in data3]

    data3_prime = filter_and_order(data1, data3_ids)
    simi_out_path = f"{simi_dir}/generation_{language}.jsonl"

    save_jsonl(simi_out_path, data3_prime)
    print(f"[INFO] Saved MA results → {simi_out_path}")

    # # ============================
    # # 4. 处理 eval_MB
    # # ============================
    # tbma_dir = f"eval_MB/results/{model}"
    # os.makedirs(tbma_dir, exist_ok=True)

    # tbma_eval_path = f"eval_MB/data/eval/eval_{language}_future.jsonl"
    # print(f"[INFO] Loading MB eval: {tbma_eval_path}")
    # data4 = load_jsonl(tbma_eval_path)

    # data4_ids = [item["id"] for item in data4]

    # data4_prime = filter_and_order(data1, data4_ids)
    # tbma_out_path = f"{tbma_dir}/generation_{language}.jsonl"

    # save_jsonl(tbma_out_path, data4_prime)
    # print(f"[INFO] Saved MB results → {tbma_out_path}")

    print("All distributions completed!\n")


if __name__ == "__main__":
    main()
