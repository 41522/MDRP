import json
import argparse

with open('config.json', 'r') as f:
    config = json.load(f)
model_generation = config.get("model_generation", "gpt-4o-mini")
language = config.get("language", "en")  # 默认使用英文

score_dict = {}
with open(f"results/{model_generation}/evaluation_{language}.jsonl", "r", encoding='utf-8') as f:
    records = [json.loads(line) for line in f]
if language == "zh":
    for record in records:
        if record['metric_zh'] not in score_dict:
            score_dict[record['metric_zh']] = []
        score_dict[record['metric_zh']].append(record[record['metric_zh']])

elif language == "en":
    for record in records:
        if record['metric_en'] not in score_dict:
            score_dict[record['metric_en']] = []
        score_dict[record['metric_en']].append(record[record['metric_en']])

for metric in score_dict:
    avg = sum(score_dict[metric]) / len(score_dict[metric])
    message = f"Metric: {metric}, Average Score: {avg:.2f}"
    with open(f"results/{model_generation}/score_{language}.txt", "a", encoding="utf-8") as f:
        f.write(message + "\n")
    print(message)