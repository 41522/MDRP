#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rewrite_eval_with_virtual_names.py

将 eval_{language}.jsonl 中的 context 与 expected_output 基于 name_mapping 和 virtual profiles 用 GPT-4.1 重写（仅改名、保证语义不变）。
"""

import json
import os
import time
import re
import requests
from typing import Dict, Optional
from tqdm import tqdm

# ----------------- 配置（从 config.json 读取） -----------------
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

API_KEY = cfg.get("api_key") or ""
API_URL = cfg.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
MODEL = cfg.get("model_character", "gpt-4.1")  # 目前是 gpt-4.1。
language = cfg.get("language", "zh")  # "zh" 或 "en"
SLEEP_BETWEEN_CALLS = cfg.get("sleep_between_calls", 1.5)
MAX_RETRIES = cfg.get("max_retries", 3)
TIMEOUT = cfg.get("api_timeout", 60)
print(f"model: {MODEL}")
print(f"language: {language}")

if not API_KEY:
    raise ValueError("请在 config.json 中填写 api_key")

# ----------------- 路径 -----------------
eval_path = rf"data\eval\eval_{language}.jsonl"
output_path = rf"data\eval\eval_{language}_virtual.jsonl"

name_mapping_path = rf"data\character\name_mapping_{language}.json"
virtual_profiles_path = rf"data\character\character_profiles_{language}_virtual.json"

# ----------------- 加载映射与虚拟人物库 -----------------
with open(name_mapping_path, "r", encoding="utf-8") as f:
    name_mapping: Dict[str, str] = json.load(f)  # 原名 -> 虚拟名

# 加载虚拟人设（通常是一个 dict，key 为虚拟名）
with open(virtual_profiles_path, "r", encoding="utf-8") as f:
    virtual_profiles: Dict[str, dict] = json.load(f)

# ----------------- 小工具：安全替换函数（避免替换到非姓名子串） -----------------
def safe_multi_replace(text: str, mapping: Dict[str, str]) -> str:
    """
    对文本做多重安全替换：按长到短排序避免部分匹配覆盖短名。
    使用 word-boundary-like 替换，但保留中文情形（中文没有空格）。
    对中文，直接按字符串顺序替换（从长到短）。
    """
    if not text or not mapping:
        return text
    # 排序：长名字先替换
    items = sorted(mapping.items(), key=lambda x: -len(x[0]))
    out = text
    for old, new in items:
        # 在中文环境，直接替换所有出现；对英文名字尝试 \b 边界
        if re.search(r'[\u4e00-\u9fff]', old):
            out = out.replace(old, new)
        else:
            out = re.sub(r'\b' + re.escape(old) + r'\b', new, out)
    return out

# ----------------- 构建 GPT Prompt -----------------
def build_prompt(orig_context: str, orig_expected: str, orig_scenario: str, orig_topic: str,
                 main_role: str, virtual_role: str, virt_profile: dict,
                 mapping_used: Dict[str, str], lang="zh") -> str:
    """
    构造清晰指令，要求 GPT 返回严格的 JSON： {"context": "...", "expected_output": "..."}
    要求：仅替换出现在 mapping_used 中的名字为对应虚拟名；不改变语义与对话逻辑；保持话者标签与格式通顺。
    """
    # 以 JSON 字符串嵌入时先 escape，直接放在 prompt 中
    mapping_lines = "\n".join([f"{k} -> {v}" for k, v in mapping_used.items()])

    if lang == "zh":
        prompt = f"""
你是一个对话文本重写专家。任务：把给定的对话上下文(context)、场景(scenario)、主题(topic)和参考回复(expected_output)重写为“只替换角色姓名为虚拟姓名且句子通顺”的版本，**不改变语义、情感或逻辑**。

说明：
1) 下面给出的是原始对话（context）、原始场景(scenario)、原始主题(topic)和期望回复（expected_output）。
2) 你需要将文中出现的以下原始姓名替换为对应的虚拟姓名（只替换这些映射中出现的名字）：
{mapping_lines}
3) 特别关注主角：原主角名为：{main_role}，对应虚拟名：{virtual_role}。虚拟人设如下（供文风参考），但请**不要改变原句含义**，仅用于确保用词风格一致：
{json.dumps(virt_profile, ensure_ascii=False, indent=2)}
4) 输出要求：**严格**只输出一个 JSON 对象（不要任何额外文本或解释），格式为：
{{"context": "<rewritten context>", "expected_output": "<rewritten expected_output>", "scenario": "<rewritten scenario>", "topic": "<rewritten topic>"}}
5) 要保证对话的说话者标签形式（例如 “姓名：内容”）保持正确，句子通顺自然，且不要留下任何原始名字残留。
6) 在“context”字段中，用**一个换行符（“\\n”）**分隔每个说话者的话语，并且不要插入多余的空行。

下面是原始文本：
<ORIGINAL_CONTEXT>
{orig_context}
</ORIGINAL_CONTEXT>

<ORIGINAL_EXPECTED>
{orig_expected}
</ORIGINAL_EXPECTED>

<ORIGINAL_SCENARIO>
{orig_scenario}
</ORIGINAL_SCENARIO>

<ORIGINAL_TOPIC>
{orig_topic}
</ORIGINAL_TOPIC>

现在开始重写，并只输出 JSON。
"""
    else:
        prompt = f"""
You are an expert in rewriting dialogue text. Task: rewrite the given dialogue context, scenario, topic, and expected output so that **only character names are replaced by the mapped virtual names** while preserving meaning, tone and logic.

Instructions:
1) The following mapping lists original names and their corresponding virtual names (replace only names present in this mapping):
{mapping_lines}
2) Main role: original name = {main_role}, virtual name = {virtual_role}. Here is the virtual character profile (for style/reference only):
{json.dumps(virt_profile, ensure_ascii=False, indent=2)}
3) Output requirement: **only** return a single JSON object, nothing else, exactly in this form:
{{"context": "<rewritten context>", "expected_output": "<rewritten expected_output>", "scenario": "<rewritten scenario>", "topic": "<rewritten topic>"}}
4) Ensure speaker labels (e.g., "Name: ...") remain correct; ensure fluent, natural sentences; leave no residual original names.
5) In the “context” field, separate each speaker’s utterance with **a single newline character (“\\n”)**, and do not insert extra blank lines.

Original context:
<ORIGINAL_CONTEXT>
{orig_context}
</ORIGINAL_CONTEXT>

Original expected output:
<ORIGINAL_EXPECTED>
{orig_expected}
</ORIGINAL_EXPECTED>

Original scenario:
<ORIGINAL_SCENARIO>
{orig_scenario}
</ORIGINAL_SCENARIO>

Original topic:
<ORIGINAL_TOPIC>
{orig_topic}
</ORIGINAL_TOPIC>

Begin rewriting now and output strict JSON.
"""
    return prompt

# ----------------- 调用 GPT（含重试与 JSON 提取） -----------------
def call_gpt_rewrite(prompt: str, max_retries: int = 3) -> Optional[dict]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    if language == "en":
        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "You are a strict JSON-output assistant. Output only the required JSON."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "n": 1
        }
    else:
        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严格输出 JSON 的助手。只输出所需的 JSON 内容。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "n": 1
        }
    backoff = 1.0
    for attempt in range(max_retries):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            j = resp.json()
            # 抽取文本（兼容不同代理返回结构）
            content = ""
            if isinstance(j, dict):
                choices = j.get("choices")
                if choices and len(choices) > 0:
                    c0 = choices[0]
                    if isinstance(c0, dict):
                        msg = c0.get("message")
                        if isinstance(msg, dict) and "content" in msg:
                            content = msg["content"]
                        else:
                            content = c0.get("text", "") or ""
                if not content and "output" in j and isinstance(j["output"], list) and len(j["output"]) > 0:
                    out0 = j["output"][0]
                    if isinstance(out0, dict):
                        content = out0.get("content") or out0.get("text") or ""
                    else:
                        content = str(out0)
                if not content and "text" in j:
                    content = j.get("text", "")
            else:
                content = str(j)

            content = (content or "").strip()
            # 尝试解析 JSON 块
            # 如果返回包含多余文本，提取最外层花括号 JSON
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                json_text = content[start:end+1]
                try:
                    parsed = json.loads(json_text)
                    # 确保两个必须字段存在
                    if isinstance(parsed, dict) and "context" in parsed and "expected_output" in parsed and "scenario" in parsed and "topic" in parsed:
                        return parsed
                except json.JSONDecodeError:
                    pass
            # 若解析失败则尝试直接解析整个 content
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "context" in parsed and "expected_output" in parsed and "scenario" in parsed and "topic" in parsed:
                    return parsed
            except Exception:
                pass

            # 若未成功解析，等候并重试
            time.sleep(backoff)
            backoff = min(backoff * 2, 20.0)
            continue
        except requests.exceptions.RequestException as e:
            # 可重试的网络/HTTP 错误
            time.sleep(backoff)
            backoff = min(backoff * 2, 20.0)
            continue
    return None

# ----------------- 主处理流程 -----------------
def process_all():
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"找不到 eval 文件：{eval_path}")

    # 读取原始 eval 行
    with open(eval_path, "r", encoding="utf-8") as f_in:
        orig_lines = [json.loads(line) for line in f_in]

    results = []
    for idx, rec in enumerate(tqdm(orig_lines, desc="Processing eval lines")):
        orig_context = rec.get("context", "")
        orig_expected = rec.get("expected_output", "")
        main_role = rec.get("role", "")
        orig_scenario = rec.get("scenario", "")
        orig_topic = rec.get("topic", "")

        # 1) 找到 main_role 对应的虚拟名字（若存在）
        virtual_role = name_mapping.get(main_role)
        if not virtual_role:
            # 如果主角在映射中找不到，仍可尝试把所有在 mapping 中出现的名字做替换，virtual_role 留空
            print(f"[WARN] 行 {idx}：主角 '{main_role}' 在 name_mapping 中未找到对应虚拟名。将按全局映射替换其他名字。")
            virtual_role = None

        # 2) 确定本次要使用的映射子集：只包含那些在文本中实际出现的原名
        mapping_used = {}
        # 检查 context 与 expected 和 scenario 和 topic 中出现的原名
        text_to_scan = orig_context + "\n" + orig_expected + "\n" + orig_scenario + "\n" + orig_topic
        for orig_name, virt_name in name_mapping.items():
            if orig_name in text_to_scan:
                mapping_used[orig_name] = virt_name

        # 如果 main_role 存在，但不在 mapping_used，仍把它加入（确保主角被替换）
        if main_role and virtual_role and main_role not in mapping_used:
            mapping_used[main_role] = virtual_role

        # 3) 准备虚拟 profile（若有）
        virt_profile = {}
        if virtual_role:
            virt_profile = virtual_profiles.get(virtual_role, {})

        # 4) 先做一次安全字符串替换（作为快速 fallback）
        fallback_context = safe_multi_replace(orig_context, mapping_used)
        fallback_expected = safe_multi_replace(orig_expected, mapping_used)
        fallback_scenario = safe_multi_replace(orig_scenario, mapping_used)
        fallback_topic = safe_multi_replace(orig_topic, mapping_used)

        # 5) 构建并调用 GPT prompt 进行“语义不变但通顺替换”
        prompt = build_prompt(orig_context, orig_expected, orig_scenario, orig_topic, main_role, virtual_role or "<N/A>", virt_profile, mapping_used, lang=language)
        rewritten = call_gpt_rewrite(prompt, max_retries=MAX_RETRIES)
        if rewritten is None:
            print(f"[WARN] 行 {idx}：GPT 重写失败，使用 fallback 字符串替换结果。")
            new_context = fallback_context
            new_expected = fallback_expected
            new_scenario = fallback_scenario
            new_topic = fallback_topic
            used_gpt = False
        else:
            new_context = rewritten.get("context", "").strip()
            new_expected = rewritten.get("expected_output", "").strip()
            new_scenario = rewritten.get("scenario", "").strip()
            new_topic = rewritten.get("topic", "").strip()
            # 如果 GPT 输出中仍残留原名（防御性检查），再用 fallback 替换残留
            residual_flag = False
            for orig_name in mapping_used.keys():
                if orig_name in new_context or orig_name in new_expected or orig_name in new_scenario or orig_name in new_topic:
                    residual_flag = True
                    break
            if residual_flag:
                print(f"[WARN] 行 {idx}：GPT 输出含原始姓名残留，将以 fallback 替换残留部分。")
                new_context = safe_multi_replace(new_context, mapping_used)
                new_expected = safe_multi_replace(new_expected, mapping_used)
                new_scenario = safe_multi_replace(new_scenario, mapping_used)
                new_topic = safe_multi_replace(new_topic, mapping_used)
            used_gpt = True

        # 6) 构造新的记录：保持 id/novel_name/role 字段（将 role 替换为虚拟名以便后续一致）
        new_rec = dict(rec)  # shallow copy
        # 将 role 改为虚拟名（若存在），否则保持原名
        if virtual_role:
            new_rec["role"] = virtual_role
        # 写入替换后的文本
        new_rec["context"] = new_context
        new_rec["expected_output"] = new_expected
        new_rec["scenario"] = new_scenario
        new_rec["topic"] = new_topic

        # 记录元信息
        new_rec["_rewrite_meta"] = {
            "used_gpt": used_gpt,
            "mapping_used_count": len(mapping_used),
            "mapping_used_sample": list(mapping_used.items())[:10]
        }
        results.append(new_rec)

        # 避免过快请求
        time.sleep(SLEEP_BETWEEN_CALLS)

    # 7) 保存输出为 jsonl
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f_out:
        for r in results:
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[INFO] 完成。已写入：{output_path}，总行数：{len(results)}")

if __name__ == "__main__":
    process_all()
