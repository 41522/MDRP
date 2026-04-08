import json
import os
import time
import requests
from tqdm import tqdm

language = "en"    # "zh" 中文 / "en" 英文

# ========== 用户配置 ==========
INPUT_FILE = f"data/character/character_profiles_{language}.json"
OUTPUT_VIRTUAL_FILE = f"data/character/character_profiles_{language}_virtual.json"
OUTPUT_MAPPING_FILE = f"data/character/name_mapping_{language}.json"
CONFIG_FILE = "config.json"  # 包含 base_url 和 api_key

print(f"language: {language}")
print(f"Input file: {INPUT_FILE}")
print(f"output virtual file: {OUTPUT_VIRTUAL_FILE}")
print(f"output mapping file: {OUTPUT_MAPPING_FILE}")

MODEL = "gpt-4.1"
SLEEP_TIME = 2.5   # API 调用间隔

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
    if language == "en":
        data = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert in rewriting structured character profiles. "
                        "Your task is to regenerate a new profile that keeps the same personality, traits, "
                        "and story background, but with all character names replaced with new fictional ones. "
                        "The structure and field names must remain identical to the original JSON. "
                        "The output must be a valid JSON without explanation."
                    )
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        }
    elif language == "zh":
        data = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是重写结构化人物资料的专家。"
                        "你的任务是重新生成一个保留相同个性、特征和故事背景的新资料，但所有角色名称均替换为新的虚构名称。"
                        "结构和字段名称必须与原始 JSON 保持一致。"
                        "输出必须是有效的 JSON，无需任何解释。"
                    )
                },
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


# ========== 构建 prompt ==========
def build_prompt(real_name, profile):
    if language == "zh":
        prompt = f"""
请将以下角色档案重写为一个“名字完全不同但语义一致”的虚拟角色。

要求：
1. 保持**相同的文化背景与时代风格**（如神话、古代、现代等）；
2. 不得出现任何原始人物姓名；
3. 新名字应自然、合理且不出戏；
4. 保持原始结构和字段完全一致；
5. 所有涉及旧名字的地方都要替换成新名字；
6. 输出为标准 JSON 格式，不要额外解释。

原始角色档案如下：
{json.dumps({real_name: profile}, ensure_ascii=False, indent=2)}
"""
    else:  # English prompt
        prompt = f"""
Rewrite the following character profile into a **new fictional character** whose name is completely different, 
but the meaning, personality, and structure remain the same.

Requirements:
1. Keep the **same cultural and temporal background** (e.g., mythology, ancient China, sci-fi, etc.);
2. Do NOT use or mention the original name;
3. The new name must sound natural and consistent with the setting;
4. Maintain identical field names and JSON structure;
5. Replace all name mentions (including in quotes or relationships);
6. Output valid JSON only, without extra commentary.

Original character profile:
{json.dumps({real_name: profile}, ensure_ascii=False, indent=2)}
"""
    return prompt


# ========== 调用 GPT 生成 ==========
def generate_virtual_profile(real_name, profile):
    prompt = build_prompt(real_name, profile)
    result = call_gpt(prompt)
    if not result:
        return None

    # 尝试解析 JSON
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

    virtual_data = {}
    name_mapping = {}

    count = 0
    for real_name, profile in tqdm(data.items(), desc="生成虚拟角色"):

        # count += 1
        # if count != 34:
        #     continue  # for testing only

        time.sleep(SLEEP_TIME)
        res = generate_virtual_profile(real_name, profile)
        if not res:
            print(f"[WARN] {real_name} 生成失败，跳过。")
            continue

        new_name = list(res.keys())[0]
        name_mapping[real_name] = new_name
        virtual_data[new_name] = res[new_name]

    os.makedirs(os.path.dirname(OUTPUT_VIRTUAL_FILE), exist_ok=True)
    with open(OUTPUT_VIRTUAL_FILE, "w", encoding="utf-8") as f:
        json.dump(virtual_data, f, ensure_ascii=False, indent=2)
    with open(OUTPUT_MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(name_mapping, f, ensure_ascii=False, indent=2)

    print("\n✅ 全部虚拟角色生成完成！")
    print(f"虚拟档案输出：{OUTPUT_VIRTUAL_FILE}")
    print(f"姓名映射输出：{OUTPUT_MAPPING_FILE}")


if __name__ == "__main__":
    main()
