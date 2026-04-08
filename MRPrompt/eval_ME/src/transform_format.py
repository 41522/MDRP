#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import copy
import os

# 读取配置，拿到模型名和语言
with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

model_generation = config.get("model_generation", "gpt-4o-mini")
language = config.get("language", "en")  # "zh" 或 "en"

# ===== 1. TBMA 对应的两个指标（固定，不再用 id2metric）=====
TBMA_METRICS = [
    ("Memory-Aligned Coherence", "记忆对齐表达连贯度"),
    ("Human-Like Enactment", "类人记忆表达自然度"),
]

# ===== 2. 读取 TBMA 这一评测点的 generation 结果 =====
# 如果你现在的文件名仍然是 generation_{language}.jsonl，就把这一行改回去：
#   input_path = f"results/{model_generation}/generation_{language}.jsonl"
input_path = f"results/{model_generation}/generation_{language}_wo_facets.jsonl"

with open(input_path, 'r', encoding='utf-8') as f:
    datas = [json.loads(line) for line in f]

results = []

# ===== 3. 对每条样本，复制两份，分别挂上 TBMA 的两个指标 =====
for data in datas:
    # 跳过 ERROR 或 None 的输出
    if data.get('model_output') is None or data.get('model_output') == "ERROR":
        continue

    # 防止连着往后续行继续生成，只取第一行
    model_output = data['model_output'].split("\n")[0]
    
    for metric_en, metric_zh in TBMA_METRICS:
        tmp = copy.deepcopy(data)
        tmp['model_output'] = model_output
        tmp['metric_en'] = metric_en
        tmp['metric_zh'] = metric_zh
        results.append(tmp)

# ===== 4. 写出带 metric 的 trans 文件 =====
os.makedirs(f"results/{model_generation}", exist_ok=True)
output_path = f"results/{model_generation}/generation_trans_{language}_wo_facets.jsonl"

with open(output_path, "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"[INFO] TBMA trans file saved to: {output_path}")
