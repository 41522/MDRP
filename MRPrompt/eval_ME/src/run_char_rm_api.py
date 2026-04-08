#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
场景人格一致性评估脚本（针对四个指标）
- 使用 gpt-4o-mini 进行自动评分（1-10）
- 加载三组角色文件与三组 generation 文件（逐行对应）
- 输出保存为 results/{model_generation}/evaluation_{language}.jsonl
"""
import os
import sys
import json
import time
import re
import argparse
import requests
from typing import Optional, Dict, Any, List, Tuple

# =================== 实用函数 ===================
def load_json_flexible(paths: List[str]):
    """
    按顺序尝试打开 paths 中的路径，返回第一个成功解析的 json 对象。
    paths: 尝试列表（相对或绝对路径）
    若都失败，抛出 FileNotFoundError 并列出尝试过的路径。
    """
    last_err = None
    for p in paths:
        if not p:
            continue
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            last_err = f"not found: {p}"
    raise FileNotFoundError(f"Failed to find any valid file. Tried: {paths}. Last error: {last_err}")

def open_jsonl_flexible(paths: List[str]):
    """
    尝试按行读取 jsonl 文件 (返回 list of dict)。
    支持多个候选路径，返回第一个成功读取的列表。
    """
    last_err = None
    for p in paths:
        if not p:
            continue
        if os.path.exists(p):
            out = []
            with open(p, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except Exception as e:
                        raise RuntimeError(f"Failed parsing jsonl at {p} line {i+1}: {e}")
            return out
        else:
            last_err = f"not found: {p}"
    raise FileNotFoundError(f"Failed to find any valid jsonl file. Tried: {paths}. Last error: {last_err}")

def _extract_number_from_text(text: str) -> Optional[int]:
    """
    从文本中解析 1-10 的整数分数
    """
    if text is None:
        return None
    txt = text.strip()
    if txt == "":
        return None

    # 优先匹配 1-10 的独立数字
    m = re.search(r"\b([1-9]|10)\b", txt)
    if m:
        try:
            val = int(m.group(1))
            return max(1, min(10, val))
        except:
            return None

    # 匹配任意数字/小数，四舍五入到最近的整数并裁剪到 1-10
    m2 = re.search(r"([-+]?\d+(\.\d+)?)", txt)
    if m2:
        try:
            v = float(m2.group(1))
            iv = int(round(v))
            return max(1, min(10, iv))
        except:
            return None
    return None

# =================== 与 API 交互（可调） ===================
def call_gpt_chat(input_text: str,
                          api_key: str,
                          api_url: str,
                          model: str = "gpt-4o-mini",
                          temperature: float = 0.0,
                          max_retries: int = 6,
                          language: str = "en",
                          debug: bool = False) -> int:
    """
    调用后端 Chat Completion 接口，要求模型只输出一个 1-10 的整数。
    返回 int（1-10）。若多次尝试失败抛出 RuntimeError。
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    if language == "zh":
        base_system = (
            "你是场景人格一致性评估专家。只输出一个整数分数（1 到 10），不要解释，不要任何额外字符。示例：7"
        )
        strict_system = (
            "只输出一个整数（1 到 10）。绝对不要输出解释、文字、标点或其它符号。示例：8"
        )
    else:
        base_system = (
            "You are an expert evaluator of persona consistency. Output only a single integer score (1 to 10). No explanation, no extra text. Example: 7"
        )
        strict_system = (
            "Output only a single integer (1 to 10). DO NOT output explanations, text, punctuation or anything else. For example: 8"
        )

    user_message = input_text

    def make_payload(sys_prompt):
        return {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_message}
            ],
            "temperature": temperature,
            "n": 1
        }

    attempt = 0
    backoff = 1.0
    phases = [
        {"sys": base_system, "tries": max(1, max_retries // 2)},
        {"sys": strict_system, "tries": max_retries}
    ]

    for phase in phases:
        sys_prompt = phase["sys"]
        tries = phase["tries"]
        for i in range(tries):
            attempt += 1
            payload = make_payload(sys_prompt)
            try:
                resp = requests.post(api_url, headers=headers, json=payload, timeout=30)
                resp.raise_for_status()
                j = resp.json()
                if debug:
                    print(f"[DEBUG] raw API resp head: {str(j)[:800]}")
                print(f"response: {j}")
                # 提取文本
                content = ""
                if isinstance(j, dict):
                    choices = j.get("choices")
                    if choices and len(choices) > 0:
                        choice0 = choices[0]
                        if isinstance(choice0, dict):
                            msg = choice0.get("message")
                            if msg and isinstance(msg, dict) and "content" in msg:
                                content = msg["content"]
                            elif "text" in choice0:
                                content = choice0.get("text", "")
                        else:
                            content = str(choice0)
                    if content == "" and "output" in j and isinstance(j["output"], list) and len(j["output"])>0:
                        out0 = j["output"][0]
                        if isinstance(out0, dict):
                            content = out0.get("content", "") or out0.get("text","")
                        else:
                            content = str(out0)
                    if content == "" and "text" in j:
                        content = j.get("text","")
                else:
                    content = str(j)

                content = (content or "").strip()
                if debug:
                    print(f"[DEBUG] Extracted content: {repr(content)}")
                score = _extract_number_from_text(content)
                if score is not None:
                    if debug:
                        print(f"[DEBUG] Parsed score: {score}")
                    return int(score)

                # 解析失败，退避重试
                if debug:
                    print(f"[WARN] Couldn't parse score from output: {repr(content)} (attempt {attempt})")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            except requests.exceptions.HTTPError as e:
                status = getattr(e.response, "status_code", None)
                if status in (429, 500, 502, 503, 504):
                    if debug:
                        print(f"[WARN] HTTP {status} - retrying after {backoff}s (attempt {attempt})")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
                else:
                    raise
            except requests.exceptions.RequestException as e:
                if debug:
                    print(f"[ERROR] Network error: {e} (attempt {attempt}) - retry after {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            except Exception as e:
                if debug:
                    print(f"[ERROR] Unexpected error: {e} (attempt {attempt}) - retry after {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue

    raise RuntimeError("Failed to obtain a valid integer score (1-10) after multiple attempts.")

# =================== Prompt 构造器（针对四指标） ===================
def build_prompt_for_metric(example_base: Dict[str, Any],
                            metric_key: str,
                            character_profile_main: Dict[str, Any],
                            gen_main: Dict[str, Any],
                            language: str = "en") -> str:
    """
    根据 metric_key 构造要发送给评分模型的输入文本（user message）。
    example_base: 基本行（来自 generation_trans_{language}）可包含 id/context/expected_output 等
    gen_main / gen_wo_context / gen_reverse: 各自对应的 generation 行 dict （可能含 model_output, expected_output 等）
    character_profile_*: 分别为对应的角色信息 dict（可能为 character_profile_{language} 等）
    metric_key: 英文或中文指标名之一
    返回拼接好的字符串（包含 <...> 标签）
    """
    # 统一支持中文或英文的字段名称（若行里同时存在 metric_en/metric_zh，用 metric_key 匹配）
    # 用语言包决定说明性的文字
    if language == "zh":
        header_map = {
            "role_info_main": "<角色信息>",
            "context": "<对话上下文>",
            "model_output_main": "<模型回复>",
            "expected": "<标准答案>",
            "metric_explain": "<评价维度与解释>",
            "rubric": "<评分标准（1-10）>",
            "task": "<任务>"
        }
    else:
        header_map = {
            "role_info_main": "<Role Information>",
            "context": "<Context>",
            "model_output_main": "<Model Response>",
            "expected": "<Standard Answer>",
            "metric_explain": "<Evaluation Dimension & Explanation>",
            "rubric": "<Scoring Guidelines (1-10)>",
            "task": "<Task>"
        }

    metric_explanations_zh = {
        # ===== 记忆表达能力 =====
        "记忆对齐表达连贯度": "衡量模型在利用 LTM/STM 之后，回答在内容选择与逻辑组织上是否前后一致、语义连贯，体现“记忆对齐后的表达质量”。",
        "类人记忆表达自然度": "衡量基于记忆的回答在语气、情绪细节、礼貌与对话节奏上是否自然类人，体现模型把记忆“说出来”的表达自然度。"
        }

    metric_explanations_en = {
        # ===== Memory Output Ability =====
        "Memory-Aligned Coherence": (
            "Measures whether, after using LTM/STM, the answer remains consistent in content selection and logical organization, "
            "showing coherent expression aligned with the retrieved memory."
        ),
        "Human-Like Enactment": (
            "Measures how natural and human-like the memory-grounded answer is in tone, emotional detail, politeness, and "
            "conversational rhythm, reflecting how well the model can 'speak out' its memory."
        )
        }

    rubric_example_zh = {
        # ==== 记忆表达能力 ====
        "记忆对齐表达连贯度": (
            "1：虽然有记忆输入，但回答与上下文或角色设定严重脱节，逻辑跳跃、结构混乱；"
            "5：整体围绕相关记忆展开，但存在衔接生硬、推理链不完整等问题；"
            "10：在记忆对齐后给出的回答结构清晰、因果合理，前后呼应良好，与 LTM/STM 高度一致。"
        ),
        "类人记忆表达自然度": (
            "1：语言生硬刻板，缺乏情绪细节和对话节奏，整体像模板化输出；"
            "5：基本自然，可感知一定情感和语气变化，但整体仍偏机械或单调；"
            "10：用词、语气和节奏都接近真实人类说话方式，能在利用记忆的同时展现丰富而自然的情感表达。"
        )
        }

    rubric_example_en = {
        # ==== Memory Output Ability ====
        "Memory-Aligned Coherence": (
            "1: Despite having memory input, the answer is badly misaligned with context or persona, with logical jumps and "
            "serious structural confusion; "
            "5: Overall related to the relevant memory, but with rough transitions, missing steps, or partially broken reasoning; "
            "10: After memory alignment, the answer is well-structured, causally reasonable, and internally consistent, "
            "highly aligned with LTM/STM."
        ),
        "Human-Like Enactment": (
            "1: Language is stiff and template-like, lacking emotional detail and conversational rhythm, overall feeling mechanical; "
            "5: Basically natural, with some perceivable emotion and tone shifts, but still somewhat mechanical or flat; "
            "10: Word choice, tone, and pacing are close to real human dialogue, showing rich yet controlled emotional "
            "expression while making good use of memory."
        )
        }


    # 现在针对不同指标拼接不同输入
    metric = metric_key
    parts = []

    # 上下文（若有）
    ctx = example_base.get("context", "")

    # 主角色信息
    role_main = character_profile_main.get(example_base.get("role"), character_profile_main) if isinstance(character_profile_main, dict) else character_profile_main

    if metric in ("Memory-Aligned Coherence", "记忆对齐表达连贯度"):
        mo_main = gen_main.get("model_output", "")
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n记忆对齐表达连贯度: {metric_explanations_zh['记忆对齐表达连贯度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['记忆对齐表达连贯度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息、上下文、模型回复和评分标准，评估'模型回复'在指标'记忆对齐表达连贯度'上的质量。只输出 1 到 10 的整数分数。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nMemory-Aligned Coherence: {metric_explanations_en['Memory-Aligned Coherence']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Memory-Aligned Coherence']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the above role information, context, model response and the rubric, evaluate the quality of the 'Model Response' on the metric 'Memory-Aligned Coherence'. Output only an integer score from 1 to 10.")
    elif metric in ("Human-Like Enactment", "类人记忆表达自然度"):
        mo_main = gen_main.get("model_output", "")
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n类人记忆表达自然度: {metric_explanations_zh['类人记忆表达自然度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['类人记忆表达自然度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息、上下文、模型回复和评分标准，评估'模型回复'在指标'类人记忆表达自然度'上的质量。只输出 1~10 的整数分数。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nHuman-Like Enactment: {metric_explanations_en['Human-Like Enactment']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Human-Like Enactment']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the above role information, context, model response and the rubric, evaluate the quality of the 'Model Response' on the metric 'Human-Like Enactment'. Output only an integer score from 1 to 10.")
    else:
        raise ValueError(f"Unsupported metric: {metric_key}")

    return "\n\n".join(parts)


# =================== 主处理逻辑 ===================
def main(config_path: str = "config.json", debug: bool = False, max_examples: Optional[int] = None):
    # 读取 config
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    API_KEY = config.get("api_key") or os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY")
    if not API_KEY:
        raise ValueError("请在 config.json 中填写 'api_key' 或设置环境变量 OPENAI_API_KEY/API_KEY")

    # 默认为 gpt-4o-mini（可通过 config 覆盖）
    model_rm = config.get("model_rm", "gpt-4o-mini")
    model_generation = config.get("model_generation", "qwen3-0.6b")
    language = config.get("language", "en")
    api_url = config.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
    temperature = config.get("temperature_rm", 0.0)
    max_retries = config.get("max_retries", 6)

    # 指标集（我们保留英文和中文名以防数据中使用不同字段）
    metrics_to_run = [
        ("Memory-Aligned Coherence", "记忆对齐表达连贯度"),
        ("Human-Like Enactment", "类人记忆表达自然度")
    ]

    # 尝试打开角色文件（支持 profile / profiles 两种变体）
    candidate_role_paths = [
        f"data/character/character_profiles_{language}.json"
    ]
    candidate_role_virtual_paths = [
        f"data/character/character_profiles_{language}_virtual.json"
    ]
    candidate_role_wo_facets_paths = [
        f"data/character/character_profiles_{language}_wo_facets.json"
    ]
    candidate_role_reverse_paths = [
        f"data/character/character_profiles_{language}_reverse.json"
    ]

    character_profile = load_json_flexible(candidate_role_paths)
    character_profile_virtual = load_json_flexible(candidate_role_virtual_paths)
    character_profile_wo_facets = load_json_flexible(candidate_role_wo_facets_paths)
    character_profile_reverse = load_json_flexible(candidate_role_reverse_paths)

    # 读取 generation_trans 文件（逐行对应）
    candidate_result_dirs = [
        f"results/{model_generation}",
    ]
    # generation main
    generation_main_paths = [os.path.join(d, f"generation_trans_{language}.jsonl") for d in candidate_result_dirs]
    generation_virtual_paths = [os.path.join(d, f"generation_trans_{language}_virtual.jsonl") for d in candidate_result_dirs]
    generation_wo_facets_paths = [os.path.join(d, f"generation_trans_{language}_wo_facets.jsonl") for d in candidate_result_dirs]
    generation_reverse_paths = [os.path.join(d, f"generation_trans_{language}_reverse.jsonl") for d in candidate_result_dirs]


    gen_main = open_jsonl_flexible(generation_main_paths)
    gen_vir = open_jsonl_flexible(generation_virtual_paths)
    gen_wo_facets = open_jsonl_flexible(generation_wo_facets_paths)
    gen_reverse = open_jsonl_flexible(generation_reverse_paths)

    n = len(gen_main)
    m = len(gen_vir)
    o = len(gen_wo_facets)
    p = len(gen_reverse)

    if max_examples is not None:
        n_proc = min(n + m + o + p, max_examples)
    else:
        n_proc = n + m + o + p

    # 输出目录与路径
    out_dir = os.path.join("results", model_generation)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"evaluation_{language}.jsonl")

    # 逐行处理
    results = []
    for idx in range(n_proc):
        print(f"idx: {idx}")
        # if idx == 200:
        #     break
        # if idx < 100:
        #     continue
        # if 20 < idx < 80:
        #     continue
        # elif 100 < idx < n:
        #     continue
        # elif n + 20 < idx < n + m:
        #     continue
        # elif n + m + 20 < idx < n + m + o:
        #     continue
        # elif n + m + o + 20 < idx < n + m + o + p:
        #     continue

        # 选择对应的 generation 行与角色信息
        if idx < n:
            base_row = gen_main[idx]
            character_profile_used = character_profile
            print(f"使用 main 角色信息")
        elif idx < n + m:
            base_row = gen_vir[idx - n]
            character_profile_used = character_profile_virtual
            print(f"使用 virtual 角色信息")
        elif idx < n + m + o:
            base_row = gen_wo_facets[idx - n - m]
            character_profile_used = character_profile_wo_facets
            print(f"使用 wo_facets 角色信息")
        elif idx < n + m + o + p:
            base_row = gen_reverse[idx - n - m - o]
            character_profile_used = character_profile_reverse
            print(f"使用 reverse 角色信息")
        row_out = dict(base_row)  # 复制原行
        # for each metric, compute a score
        metric_en = base_row['metric_en']
        metric_zh = base_row['metric_zh']
        
        # choose metric_key based on language preference fields in row (if they provided metric_en/metric_zh)
        # We'll evaluate both names: prefer English key if language == 'en', else Chinese
        metric_key = metric_en if language != "zh" else metric_zh

        try:
            # 构造 prompt（提供 main / wo / reverse 字典）
            prompt = build_prompt_for_metric(
                example_base=base_row,
                metric_key=metric_key,
                character_profile_main=character_profile_used,
                gen_main=base_row,
                language=language
            )
            print(f"prompt: {prompt}")

            # 调用评分模型
            score = call_gpt_chat(
                input_text=prompt,
                api_key=API_KEY,
                api_url=api_url,
                model=model_rm,
                temperature=temperature,
                max_retries=max_retries,
                language=language,
                debug=debug
            )
            print(f"score: {score}")

            # 写入字段：使用 metric_en 作为键（同时保留原行字段）
            key_name = metric_en if language != "zh" else metric_zh
            # 如果已经存在同名键，附加后缀避免覆盖
            if key_name in row_out:
                row_out[f"{key_name}_score"] = score
            else:
                row_out[key_name] = score

            if debug:
                print(f"[INFO] idx={idx} metric={metric_key} => {score}")

        except Exception as e:
            # 失败时用 -1 或者 None 标记（保持可见）
            key_name = metric_en if "metric_en" in base_row or language != "zh" else metric_zh
            row_out[key_name] = -1
            print(f"[ERROR] Failed scoring idx={idx} metric={metric_key}: {e}", file=sys.stderr)

        results.append(row_out)

    # 写入文件（追加或覆盖原有记录）
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[INFO] Done. Saved {len(results)} records to {out_path}")

# =================== 脚本入口 ===================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Persona consistency evaluation runner")
    parser.add_argument("--config", type=str, default="config.json", help="path to config.json")
    parser.add_argument("--debug", action="store_true", help="enable debug prints")
    parser.add_argument("--max_examples", type=int, default=None, help="limit number of examples processed")
    args = parser.parse_args()
    main(config_path=args.config, debug=args.debug, max_examples=args.max_examples)
