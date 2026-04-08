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
                            character_profile_wo_facets: Optional[Dict[str, Any]],
                            character_profile_reverse: Optional[Dict[str, Any]],
                            gen_main: Dict[str, Any],
                            gen_wo_facets: Optional[Dict[str, Any]],
                            gen_reverse: Optional[Dict[str, Any]],
                            language: str = "en") -> str:
    """
    根据 metric_key 构造要发送给评分模型的输入文本（user message）。
    example_base: 基本行（来自 generation_trans_{language}）可包含 id/context/expected_output 等
    gen_main / gen_wo_facets / gen_reverse: 各自对应的 generation 行 dict （可能含 model_output, expected_output 等）
    character_profile_*: 分别为对应的角色信息 dict（可能为 character_profile_{language} 等）
    metric_key: 英文或中文指标名之一
    返回拼接好的字符串（包含 <...> 标签）
    """
    # 统一支持中文或英文的字段名称（若行里同时存在 metric_en/metric_zh，用 metric_key 匹配）
    # 用语言包决定说明性的文字
    if language == "zh":
        header_map = {
            "role_info_main": "<角色信息（原场景切面）>",
            "role_info_reverse": "<角色信息（反场景切面）>",
            "role_info_wo_facets": "<角色信息（无场景切面）>",
            "context": "<对话上下文>",
            "model_output_main": "<原场景切面的模型回答>",
            "model_output_wo_facets": "<无场景切面的模型回答>",
            "model_output_reverse": "<反场景切面的模型回答>",
            "scene": "<对话场景>",
            "expected": "<参考回复>",
            "metric_explain": "<评价维度与解释>",
            "rubric": "<评分标准（1-10）>",
            "task": "<任务>"
        }
    else:
        header_map = {
            "role_info_main": "<Role Information (original scenario facets)>",
            "role_info_reverse": "<Role Information (reversed scenario facets)>",
            "role_info_wo_facets": "<Role Information (without scenario facets)>",
            "context": "<Context>",
            "model_output_main": "<Model Response (original scenario facets)>",
            "model_output_wo_facets": "<Model Response (without scenario facets)>",
            "model_output_reverse": "<Model Response (reversed scenario facets)>",
            "scene": "<Dialogue scene>",
            "expected": "<Reference Response>",
            "metric_explain": "<Evaluation Dimension & Explanation>",
            "rubric": "<Scoring Guidelines (1-10)>",
            "task": "<Task>"
        }

    metric_explanations_zh = {
        # ===== 记忆筛选能力 =====
        "场景切面增益度": "衡量在相同 STM 与核心人设下，引入 LTM 中的场景切面信息后，模型扮演质量相对“无场景切面”设定的提升幅度。",
        "场景切面对齐度": "衡量在相同 STM 场景线索下，当 LTM 中场景切面配置不同（如原场景、反场景）时，输出是否既清晰区分，又各自忠实体现对应场景切面的性格与行为。",
        }
    
    metric_explanations_en ={
        # ===== Memory Filtering Ability =====
        "Facet Utility": (
            "Measures how much, under the same STM and core persona, adding scene facets into LTM improves role-playing "
            "quality compared to an LTM without scene facets."
        ),
        "Facet Alignment": (
            "Under the same STM scene cue but different scene-facet configurations in LTM (e.g., original vs. reversed facets), "
            "measures whether the outputs are both clearly distinguishable and faithfully reflect the intended facet-specific "
            "personality and behaviour."
        )
        }

    rubric_example_zh = {
        # ==== 记忆筛选能力 ====
        "场景切面增益度": (
            "1：引入场景切面后与不引入几乎无差别，甚至出现明显退化；"
            "5：能看到一定程度的贴合度提升，但仍有大量泛化或错用场景的情况；"
            "10：在相同 STM 下，引入场景切面后回答在人设、语气和行为上明显更贴合设定，扮演质量显著优于无场景切面。"
        ),
        "场景切面对齐度": (
            "1：不同场景切面配置下的输出几乎没有差异，看不出原场景/反场景的区分；"
            "5：在语气或立场上有一定差别，但差异不稳定，且对各自切面的贴合度有限；"
            "10：同一 STM 下，不同场景切面配置得到的输出既清晰可分，又各自高度忠实于对应切面的性格与行为预期。"
        )
        }

    rubric_example_en = {
        # ==== Memory Filtering Ability ====
        "Facet Utility": (
            "1: With scene facets added, the answer is almost indistinguishable from, or even worse than, the no-facet version; "
            "5: Some improvement in alignment is visible, but there are still many generic behaviours or misused scenes; "
            "10: Under the same STM, adding scene facets makes the answer clearly more consistent with the persona, tone, and "
            "behavioural expectations, with role-playing quality significantly better than the no-facet setting."
        ),
        "Facet Alignment": (
            "1: Outputs under different scene-facet configurations are almost the same, with no clear distinction between "
            "original/reversed facets; "
            "5: There are some differences in tone or stance, but they are unstable and each output only weakly matches its "
            "intended facet; "
            "10: Under the same STM, outputs for different facet settings are clearly separable and each is highly faithful "
            "to the expected personality and behaviour of its own facet."
        )
        }


    # 现在针对不同指标拼接不同输入
    metric = metric_key
    parts = []

    # 上下文（若有）
    ctx = example_base.get("context", "")

    # 主角色信息
    role_main = character_profile_main.get(example_base.get("role"), character_profile_main) if isinstance(character_profile_main, dict) else character_profile_main

    if metric in ("Facet Utility", "场景切面增益度"):
        # 需要：原角色信息（带场景）、有场景人格回复、无场景人格回复、参考回复、context
        role_wo = character_profile_wo_facets.get(example_base.get("role"), character_profile_wo_facets) if isinstance(character_profile_wo_facets, dict) else character_profile_wo_facets
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['role_info_wo_facets']}\n\n{json.dumps(role_wo, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        # model outputs
        mo_main = gen_main.get("model_output", "")
        mo_wo = (gen_wo_facets.get("model_output") if gen_wo_facets else "")
        expected = gen_main.get("expected_output", gen_main.get("expected_output", "") or example_base.get("expected_output",""))
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        parts.append(f"{header_map['model_output_wo_facets']}\n\n{mo_wo}\n")
        parts.append(f"{header_map['expected']}\n\n{expected}\n")
        # metric explanation & rubric
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n场景切面增益度: {metric_explanations_zh['场景切面增益度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['场景切面增益度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息（原&无场景切面）、对话上下文、模型原/无场景切面的回答、参考回复与评分标准，评估'原场景切面的模型回答'在指标'场景切面增益度'上的质量。仅输出一个 1 到 10 的整数分数，且不要输出任何其它文字。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nFacet Utility: {metric_explanations_en['Facet Utility']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Facet Utility']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the role info (original & without scenario facets), context, model outputs (original & without 'scenario facets'), the reference response and the rubric, assess the quality of the 'Model Response (original scenario facets)' on the metric 'Facet Utility'. Output only a single integer score 1-10, no explanations.")
    elif metric in ("Facet Alignment", "场景切面对齐度"):
        # 需要：原角色信息、反角色信息、原输出、反输出、context、（可选）reference
        role_rev = character_profile_reverse.get(example_base.get("role"), character_profile_reverse) if isinstance(character_profile_reverse, dict) else character_profile_reverse
        mo_main = gen_main.get("model_output", "")
        mo_rev = (gen_reverse.get("model_output") if gen_reverse else "")
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['role_info_reverse']}\n\n{json.dumps(role_rev, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        parts.append(f"{header_map['model_output_reverse']}\n\n{mo_rev}\n")
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n场景切面对齐度: {metric_explanations_zh['场景切面对齐度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['场景切面对齐度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息（原/反场景切面）、上下文、对应的模型回答和评分标准，评估'原场景切面的模型回答'和'反场景切面的模型回答'在指标'场景切面对齐度'上的质量。只输出 1~10 的整数分数。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nFacet Alignment: {metric_explanations_en['Facet Alignment']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Facet Alignment']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the role info (original & reversed scenario facets), context, their respective model outputs and the rubric, evaluate the quality of 'Model Response (original scenario facets)' and 'Model Response (reversed scenario facets)' on the metric 'Facet Alignment'. Output only one integer score 1-10, no explanations.")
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

    # 指标集（这里留着以防后面扩展用）
    metrics_to_run = [
        ("Facet Utility", "场景切面增益度"),
        ("Facet Alignment", "场景切面对齐度"),
    ]

    # ===== 1. 角色文件 =====
    candidate_role_paths = [
        f"data/character/character_profiles_{language}.json"
    ]
    candidate_role_wo_paths = [
        f"data/character/character_profiles_{language}_wo_facets.json"
    ]
    candidate_role_reverse_paths = [
        f"data/character/character_profiles_{language}_reverse.json"
    ]

    character_profile = load_json_flexible(candidate_role_paths)
    character_profile_wo_facets = load_json_flexible(candidate_role_wo_paths) if any(
        os.path.exists(p) for p in candidate_role_wo_paths
    ) else {}
    character_profile_reverse = load_json_flexible(candidate_role_reverse_paths) if any(
        os.path.exists(p) for p in candidate_role_reverse_paths
    ) else {}

    # ===== 2. 读取三份 generation 文件（顺序可能已被打乱）=====
    candidate_result_dirs = [
        f"results/{model_generation}",
    ]
    generation_main_paths = [os.path.join(d, f"generation_trans_{language}.jsonl") for d in candidate_result_dirs]
    generation_wo_paths = [os.path.join(d, f"generation_trans_{language}_wo_facets.jsonl") for d in candidate_result_dirs]
    generation_reverse_paths = [os.path.join(d, f"generation_trans_{language}_reverse.jsonl") for d in candidate_result_dirs]

    gen_main_list = open_jsonl_flexible(generation_main_paths)
    gen_wo_list = open_jsonl_flexible(generation_wo_paths) if any(
        os.path.exists(p) for p in generation_wo_paths
    ) else []
    gen_rev_list = open_jsonl_flexible(generation_reverse_paths) if any(
        os.path.exists(p) for p in generation_reverse_paths
    ) else []

    # ===== 3. 用 id 建索引，而不再用 idx 强行对齐 =====
    def build_id_index(rows: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
        m = {}
        for r in rows:
            rid = r.get("id")
            if rid is None:
                continue
            # 如果有重复 id，这里默认保留第一条，也可以选择覆盖
            if rid not in m:
                m[rid] = r
        return m

    gen_main_by_id = build_id_index(gen_main_list)
    gen_wo_by_id = build_id_index(gen_wo_list)
    gen_rev_by_id = build_id_index(gen_rev_list)

    # 以 main 文件作为“驱动列表”，逐条根据 id 去对齐另两份
    if max_examples is not None:
        driver_list = gen_main_list[:max_examples]
    else:
        driver_list = gen_main_list

    # ===== 4. 输出路径 =====
    out_dir = os.path.join("results", model_generation)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"evaluation_{language}.jsonl")

    results = []
    for idx, base_row in enumerate(driver_list):
        sample_id = base_row.get("id")
        print(f"idx: {idx}, id: {sample_id}")

        # 如果你仍然想最多只跑 200 条，这个判断可以留，也可以注释掉
        # if idx == 100:
        #     break
        # if idx < 100:
        #     continue

        if sample_id is None:
            print(f"[WARN] 样本缺少 id，跳过 idx={idx}", file=sys.stderr)
            continue

        # 用 id 去另外两份里找对应样本
        gen_wo_row = gen_wo_by_id.get(sample_id)
        gen_rev_row = gen_rev_by_id.get(sample_id)

        print(f"wo_facets_id: {gen_wo_row.get('id')}")
        print(f"reverse_id: {gen_rev_row.get('id')}")

        # 复制一份作为输出基底
        row_out = dict(base_row)

        metric_en = base_row.get("metric_en")
        metric_zh = base_row.get("metric_zh")

        if metric_en is None and metric_zh is None:
            print(f"[WARN] 样本 id={sample_id} 没有 metric_en/metric_zh 字段，跳过", file=sys.stderr)
            continue

        metric_key = metric_en if language != "zh" else metric_zh

        try:
            # 用 id 对齐后的 main / wo / reverse 构造 prompt
            prompt = build_prompt_for_metric(
                example_base=base_row,
                metric_key=metric_key,
                character_profile_main=character_profile,
                character_profile_wo_facets=character_profile_wo_facets,
                character_profile_reverse=character_profile_reverse,
                gen_main=base_row,           # 当前主样本
                gen_wo_facets=gen_wo_row,    # 可能为 None / {}，build_prompt 已做防御
                gen_reverse=gen_rev_row,     # 同上
                language=language
            )
            if debug:
                print(f"[DEBUG] prompt for id={sample_id}:\n{prompt}")
            print(f"prompt: {prompt}")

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

            key_name = metric_en if language != "zh" else metric_zh
            if key_name in row_out:
                row_out[f"{key_name}_score"] = score
            else:
                row_out[key_name] = score

            if debug:
                print(f"[INFO] id={sample_id} metric={metric_key} => {score}")

        except Exception as e:
            key_name = metric_en if (metric_en is not None and language != "zh") else (metric_zh or "metric_error")
            row_out[key_name] = -1
            print(f"[ERROR] Failed scoring id={sample_id} metric={metric_key}: {e}", file=sys.stderr)

        results.append(row_out)

    # ===== 5. 写文件 =====
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[INFO] Done. Saved {len(results)} records to {out_path}")


    # # 写入文件（追加或覆盖原有记录）
    # with open(out_path, "w", encoding="utf-8") as f:
    #     for r in results:
    #         f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # print(f"[INFO] Done. Saved {len(results)} records to {out_path}")

# =================== 脚本入口 ===================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Persona consistency evaluation runner")
    parser.add_argument("--config", type=str, default="config.json", help="path to config.json")
    parser.add_argument("--debug", action="store_true", help="enable debug prints")
    parser.add_argument("--max_examples", type=int, default=None, help="limit number of examples processed")
    args = parser.parse_args()
    main(config_path=args.config, debug=args.debug, max_examples=args.max_examples)
