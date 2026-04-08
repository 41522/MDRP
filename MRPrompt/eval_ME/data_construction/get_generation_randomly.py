import os
import argparse
import subprocess


def copy_first_n_lines(src_path, dst_path, n=40, mode="w"):
    """
    从 src_path 读取前 n 行写入 dst_path。
    mode="w" → 覆写
    mode="a" → 追加
    """
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"源文件不存在：{src_path}")

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    lines = []
    with open(src_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            if line.strip():
                lines.append(line.rstrip("\n"))

    with open(dst_path, mode, encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"[OK] {src_path} → {dst_path} 取前 {len(lines)} 行（mode={mode}）")


def main(model_generation: str, language: str):
    """
    当前目录要求为：
    F:\研究生\科研\实验室\paper_1\memory\origin_framework
    """

    # 创建 eval_ME/results/{model_generation}
    eval_meq_result_dir = os.path.join("eval_ME", "results", model_generation)
    os.makedirs(eval_meq_result_dir, exist_ok=True)

    print(f"[OK] 目录已创建/存在：{eval_meq_result_dir}")

    # Step 1
    src_1 = os.path.join("eval_MS", "results", model_generation, f"generation_{language}_reverse.jsonl")
    dst_1 = os.path.join(eval_meq_result_dir, f"generation_{language}_reverse.jsonl")
    copy_first_n_lines(src_1, dst_1, n=40, mode="w")

    # Step 2
    src_2 = os.path.join("eval_MS", "results", model_generation, f"generation_{language}_wo_facets.jsonl")
    dst_2 = os.path.join(eval_meq_result_dir, f"generation_{language}_wo_facets.jsonl")
    copy_first_n_lines(src_2, dst_2, n=40, mode="w")

    # Step 3
    src_3 = os.path.join("new_datasets", "results", model_generation, f"generation_{language}.jsonl")
    dst_3 = os.path.join(eval_meq_result_dir, f"generation_{language}.jsonl")
    copy_first_n_lines(src_3, dst_3, n=40, mode="w")

    # Step 4
    src_4 = os.path.join("eval_MA", "results", model_generation, f"generation_{language}_virtual.jsonl")
    dst_4 = os.path.join(eval_meq_result_dir, f"generation_{language}_virtual.jsonl")
    copy_first_n_lines(src_4, dst_4, n=40, mode="w")

    # Step 5（追加模式）
    src_5 = os.path.join("eval_MB", "results", model_generation, f"generation_{language}_future.jsonl")
    dst_5 = os.path.join(eval_meq_result_dir, f"generation_{language}.jsonl")  # 追加到 Step3 的文件
    copy_first_n_lines(src_5, dst_5, n=40, mode="a")

    print("[ALL DONE] 所有步骤已完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_generation", required=True, type=str,
                        help="例如：gpt-4o-mini / Llama-3.2-1B-Instruct 等")
    parser.add_argument("--language", required=True, type=str,
                        help="例如：en / zh")
    args = parser.parse_args()

    main(args.model_generation, args.language)
