import json
import os
import time
import argparse
import requests
from tqdm import tqdm

# ========== 命令行参数 ==========
parser = argparse.ArgumentParser(description="生成 context 相反的角色配置文件")
parser.add_argument("--input", required=True, help="输入文件路径，如 data/character/character_profiles_en.json")
parser.add_argument("--output", required=True, help="输出文件路径，如 data/character/character_profiles_en_wo_context.json")
parser.add_argument("--config", default="config.json", help="包含 base_url 和 api_key 的配置文件")
parser.add_argument("--language", default="en", choices=["zh", "en"], help="语言，可选 zh / en")
parser.add_argument("--model", default="gpt-4.1", help="使用的模型名")
parser.add_argument("--sleep", type=float, default=2.5, help="API 调用间隔秒数")
args = parser.parse_args()

INPUT_FILE = args.input
OUTPUT_FILE = args.output
CONFIG_FILE = args.config
LANGUAGE = args.language
MODEL = args.model
SLEEP_TIME = args.sleep

print(f"language: {LANGUAGE}")
print(f"input file: {INPUT_FILE}")
print(f"output file: {OUTPUT_FILE}")
print(f"using model:{MODEL}")

# ========== 读取配置 ==========
with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    cfg = json.load(f)
API_URL = cfg.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
API_KEY = cfg.get("api_key", "")


# ========== 通用 API 调用 ==========
def call_gpt(prompt, model=MODEL, temperature=0.7, max_retries=3):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }

    if LANGUAGE == "en":
        sys_prompt = (
            "You are an expert in personality modeling. "
            "Given a structured character profile, regenerate the profile with the **same structure**, "
            "but modify ONLY the 'scene_facets' field so that its described personality facets "
            "are **opposite in nature** to the original. "
            "Do not change any other field. "
            "The output must be valid JSON without extra commentary."
        )
    else:
        sys_prompt = (
            "你是一个性格建模专家。"
            "给定一个结构化的人物档案，请生成一个**结构完全相同**的新档案，"
            "但仅修改 `scene_facets` 字段，使其描述的场景性格与原始档案**完全相反**。"
            "其他字段必须保持不变。"
            "输出必须是合法的 JSON，不能包含任何解释。"
        )

    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(API_URL, headers=headers, json=data, timeout=120)
            if resp.status_code == 200:
                out = resp.json()
                return out["choices"][0]["message"]["content"].strip()
            else:
                print(f"[WARN] API {resp.status_code}: {resp.text}")
        except Exception as e:
            print(f"[ERROR] API 调用失败 ({e})，重试中...")
        time.sleep(3)
    return None


# ========== prompt 构造 ==========
def build_prompt(real_name, profile):
    if LANGUAGE == "zh":
        prompt = f"""
请仅修改以下角色档案中的 `scene_facets` 字段，使其性格描述与原始档案**完全相反**。

要求：
1. 保持整体文化背景、身份、故事背景不变；
2. 除 scene_facets 外，其他字段内容必须原样保留；
3. 输出标准 JSON 格式，不要解释。

原始角色档案如下：
{json.dumps({real_name: profile}, ensure_ascii=False, indent=2)}
"""
    else:
        prompt = f"""
Please modify ONLY the 'scene_facets' field of the following character profile so that the personality traits 
described in it are **completely opposite** to the original.

Requirements:
1. Keep cultural background, identity, and storyline the same;
2. All fields except 'scene_facets' must remain identical;
3. Output valid JSON only, without any commentary.

Original character profile:
{json.dumps({real_name: profile}, ensure_ascii=False, indent=2)}
"""
    return prompt


# ========== 调用 GPT 生成 ==========
def generate_reverse_profile(real_name, profile):
    prompt = build_prompt(real_name, profile)
    result = call_gpt(prompt)
    if not result:
        return None

    try:
        parsed = json.loads(result)
        return parsed
    except json.JSONDecodeError:
        try:
            start = result.find("{")
            end = result.rfind("}")
            json_text = result[start:end+1]
            parsed = json.loads(json_text)
            return parsed
        except Exception:
            print(f"[WARN] {real_name} 输出解析失败，保留原文。")
            return None


# ========== 主流程 ==========
def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    reversed_data = {}

    count = 0
    for real_name, profile in tqdm(data.items(), desc="生成相反场景性格角色"):

        # count += 1
        # if count > 1:
        #     break  # for testing only

        time.sleep(SLEEP_TIME)
        res = generate_reverse_profile(real_name, profile)
        if not res:
            print(f"[WARN] {real_name} 生成失败，跳过。")
            continue

        new_name = list(res.keys())[0]
        reversed_data[new_name] = res[new_name]

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(reversed_data, f, ensure_ascii=False, indent=2)

    print("\n✅ 全部反向角色生成完成！")
    print(f"输出文件：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
