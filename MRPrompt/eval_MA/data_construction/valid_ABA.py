# check_ABA_dialogues_simple.py
# 功能：
# 从 eval_origin_{language}.jsonl 中筛选严格的 A-B-A-B... 对话；
# 若不符合条件，则输出对应行号。

import json
import argparse
from tqdm import tqdm


def make_inputs(context, language="en"):
    """将原始对话文本拆分为 [{'from':角色, 'value':内容}, ...]"""
    dialogues = context.strip().split('\n')
    inputs = []
    sep = "：" if language == "zh" else ":"
    for dial in dialogues:
        if sep not in dial:
            continue
        role = dial.split(sep)[0].strip()
        dial = sep.join(dial.split(sep)[1:]).strip()
        if role and dial:
            inputs.append({"from": role, "value": dial})
    return inputs


def is_strict_ABA(dialogues):
    """判断是否为严格 A-B-A-B... 结构"""
    if len(dialogues) < 2:
        return False
    speakers = [d["from"] for d in dialogues]
    # 只允许两个角色
    if len(set(speakers)) != 2:
        return False
    # 必须交替出现
    for i in range(1, len(speakers)):
        if speakers[i] == speakers[i - 1]:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="筛选严格 A-B-A-B 对话（不合并）")
    parser.add_argument("--input", required=True, help="输入 eval_origin_{language}.jsonl 文件路径")
    parser.add_argument("--language", type=str, default="en", help="语言: en 或 zh")
    args = parser.parse_args()

    invalid_indices = []

    with open(args.input, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="检查对话结构"), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_indices.append((i, "JSON解析失败"))
                continue

            context = record.get("context", "")
            if not context:
                invalid_indices.append((i, "缺少context"))
                continue

            dialogues = make_inputs(context, args.language)

            if not is_strict_ABA(dialogues):
                invalid_indices.append((i, "非严格ABA"))

    print("\n====== 检查结果 ======")
    if not invalid_indices:
        print("✅ 所有对话均为严格 A-B-A-B 结构。")
    else:
        print(f"❌ 共发现 {len(invalid_indices)} 条非严格 ABA 对话：")
        for idx, reason in invalid_indices:
            print(f"行 {idx}: {reason}")


if __name__ == "__main__":
    main()
