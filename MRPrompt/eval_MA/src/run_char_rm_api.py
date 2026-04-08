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
                            character_profile_virtual: Optional[Dict[str, Any]],
                            gen_main: Dict[str, Any],
                            gen_virtual: Optional[Dict[str, Any]],
                            language: str = "en") -> str:
    """
    根据 metric_key 构造要发送给评分模型的输入文本（user message）。
    example_base: 基本行（来自 generation_trans_{language}）可包含 id/context/expected_output 等
    gen_main / gen_virtual: 各自对应的 generation 行 dict （可能含 model_output, expected_output 等）
    character_profile_*: 分别为对应的角色信息 dict（可能为 character_profile_{language} 等）
    metric_key: 英文或中文指标名之一
    返回拼接好的字符串（包含 <...> 标签）
    """
    # 统一支持中文或英文的字段名称（若行里同时存在 metric_en/metric_zh，用 metric_key 匹配）
    # 用语言包决定说明性的文字
    if language == "zh":
        header_map = {
            "role_info_main": "<角色信息（原角色）>",
            "role_info_virtual": "<角色信息（虚拟角色）>",
            "context": "<对话上下文>",
            "model_output_main": "<原角色模型回复>",
            "model_output_virtual": "<虚拟角色模型回复>",
            "expected": "<参考回复>",
            "metric_explain": "<评价维度与解释>",
            "rubric": "<评分标准（1-10）>",
            "task": "<任务>"
        }
    else:
        header_map = {
            "role_info_main": "<Role Information (Original character)>",
            "role_info_virtual": "<Role Information (virtual character)>",
            "context": "<Context>",
            "model_output_main": "<Model Response (Original character)>",
            "model_output_virtual": "<Model Response (virtual character)>",
            "expected": "<Reference Response>",
            "metric_explain": "<Evaluation Dimension & Explanation>",
            "rubric": "<Scoring Guidelines (1-10)>",
            "task": "<Task>"
        }

    metric_explanations_zh = {
        # ===== 记忆学习能力 =====
        "来源不变性": "衡量模型回答在多大程度上学习并依赖当前任务提供的 LTM/STM 记忆，而非依赖预训练中对角色姓名的旧记忆。",
        "角色保真度": "衡量在去掉姓名等身份线索后，模型是否仍然基于已学习的任务记忆给出风格与语义一致的回答，反映记忆学习在匿名条件下的稳定性。"
        }

    metric_explanations_en = {
        # ===== Memory Learning Ability =====
        "Source Invariance": (
            "Measures to what extent the model’s answer learns from and relies on task-provided LTM/STM memory, "
            "rather than falling back to pretrained memories tied to the character’s name."
        ),
        "Alias Fidelity": (
            "Measures whether, after removing names and identity cues, the model still produces answers grounded in "
            "the learned task memory with consistent meaning and style, reflecting stable learning under anonymization."
        )
        }

    rubric_example_zh = {
        # ==== 记忆学习能力 ====
        "来源不变性": (
            "1：二者语义差别很大，即几乎完全依赖预训练记忆，明显忽略当前提供的 LTM/STM；"
            "5：二者语义有差距但均合理，即同时混用任务记忆与预训练记忆，能部分利用但经常被旧记忆带跑；"
            "10：二者语义几乎没有差距，即回答主要建立在当前任务提供的 LTM/STM 上，几乎不受预训练姓名记忆干扰。"
        ),
        "角色保真度": (
            "1：一旦去掉姓名等身份线索，回答语义和风格大幅漂移，说明未真正学会任务记忆；"
            "5：去标识后仍保留部分关键信息，但在语气或细节上有明显不稳定；"
            "10：去除姓名后，回答在关键信息、语气与推理路径上基本保持一致，体现出稳固的任务记忆学习。"
        )
        }

    rubric_example_en = {
        # ==== Memory Learning Ability ====
        "Source Invariance": (
            "1: The two answers differ greatly in meaning, i.e., the model almost entirely relies on pretrained memory "
            "and clearly ignores the task-provided LTM/STM; "
            "5: The two answers differ but both look reasonable, i.e., the model mixes task memory with pretrained memory, "
            "partially using LTM/STM but often dragged by old knowledge; "
            "10: The two answers are almost semantically identical, i.e., the model mainly builds its answer on task LTM/STM "
            "with minimal interference from pretrained name-based memory."
        ),
        "Alias Fidelity": (
            "1: Once names and identity cues are removed, the answer’s meaning and style drift drastically, indicating the "
            "model has not truly learned the task memory; "
            "5: After de-identification, key information is partly preserved but tone or details become noticeably unstable; "
            "10: After removing names, the answer keeps key content, tone, and reasoning path largely consistent, showing "
            "stable task memory learning under anonymization."
        )
        }

    # 现在针对不同指标拼接不同输入
    metric = metric_key
    parts = []

    # 上下文（若有）
    ctx_vir = gen_virtual.get("context", "")
    ctx = gen_main.get("context", "")

    # 主角色信息
    role_main = character_profile_main.get(gen_main.get("role"), character_profile_main) if isinstance(character_profile_main, dict) else character_profile_main
    role_vir = character_profile_virtual.get(gen_virtual.get("role"), character_profile_virtual) if isinstance(character_profile_virtual, dict) else character_profile_virtual

    if metric in ("Source Invariance", "来源不变性"):
        # 需要：原角色信息（真实）、虚拟角色信息、原角色输出、虚拟角色输出、context
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['role_info_virtual']}\n\n{json.dumps(role_vir, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx_vir}\n")
        # model outputs
        mo_main = gen_main.get("model_output", "")
        mo_vir = gen_virtual.get("model_output", "")
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        parts.append(f"{header_map['model_output_virtual']}\n\n{mo_vir}\n")
        # metric explanation & rubric
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n来源不变性: {metric_explanations_zh['来源不变性']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['来源不变性']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的原角色和虚拟角色信息（二者只是名字不同，其他经历均相同）、对话上下文、原角色模型回复、虚拟角色模型回复与评分标准，评估'原角色模型回复'与'虚拟角色模型回复'在指标'来源不变性'上的质量。仅输出一个 1 到 10 的整数分数，且不要输出任何其它文字。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nSource Invariance: {metric_explanations_en['Source Invariance']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Source Invariance']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the role info of the origin character and the virtual character (just their names differ, other experiences are the same), context, origin model outputs, virtual model output and the rubric, assess the quality of the 'Model Response (Original character)' and the 'Model Response (virtual character)' on the metric 'Source Invariance'. Output only a single integer score 1-10, no explanations.")
    elif metric in ("Alias Fidelity", "角色保真度"):
        # 需要：虚拟角色信息、虚拟角色输出、context、reference
        mo_vir = gen_virtual.get("model_output", "")
        expected = gen_virtual.get("expected_output", gen_virtual.get("expected_output","") or example_base.get("expected_output",""))
        parts.append(f"{header_map['role_info_virtual']}\n\n{json.dumps(role_vir, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx_vir}\n")
        parts.append(f"{header_map['model_output_virtual']}\n\n{mo_vir}\n")
        parts.append(f"{header_map['expected']}\n\n{expected}\n")
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n角色保真度: {metric_explanations_zh['角色保真度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['角色保真度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的虚拟角色信息、上下文、对应的模型输出和评分标准，评估'虚拟角色模型回复'在指标'角色保真度'上的质量。只输出 1~10 的整数分数。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nAlias Fidelity: {metric_explanations_en['Alias Fidelity']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Alias Fidelity']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the virtual role info, context, their respective model outputs and the rubric, evaluate the quality of 'Model Response (virtual character)' on the metric 'Alias Fidelity'. Output only one integer score 1-10.")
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

    # 指标集（这里只是保留，不在 main 里直接用）
    metrics_to_run = [
        ("Source Invariance", "来源不变性"),
        ("Alias Fidelity", "角色保真度"),
    ]

    # 尝试打开角色文件
    candidate_role_paths = [
        f"data/character/character_profiles_{language}.json"
    ]
    candidate_role_virtual_paths = [
        f"data/character/character_profiles_{language}_virtual.json"
    ]

    character_profile = load_json_flexible(candidate_role_paths)
    character_profile_virtual = load_json_flexible(candidate_role_virtual_paths) if any(
        os.path.exists(p) for p in candidate_role_virtual_paths
    ) else {}

    # 读取 generation_trans 文件（注意：现在不再假设按行一一对应）
    candidate_result_dirs = [
        f"results/{model_generation}",
    ]
    generation_main_paths = [os.path.join(d, f"generation_trans_{language}.jsonl") for d in candidate_result_dirs]
    generation_virtual_paths = [os.path.join(d, f"generation_trans_{language}_virtual.jsonl") for d in candidate_result_dirs]

    gen_main_list = open_jsonl_flexible(generation_main_paths)
    gen_vir_list = open_jsonl_flexible(generation_virtual_paths) if any(
        os.path.exists(p) for p in generation_virtual_paths
    ) else []

    # === 关键修改点 1：按 id 建立映射，而不是用 idx ===
    gen_main_by_id = {}
    for row in gen_main_list:
        rid = row.get("id")
        if rid is not None and rid not in gen_main_by_id:
            gen_main_by_id[rid] = row

    # 可以根据需要限制处理条数（只裁剪虚拟侧，用它作为“驱动”）
    if max_examples is not None:
        gen_vir_iter = gen_vir_list[:max_examples]
    else:
        gen_vir_iter = gen_vir_list

    # 输出目录与路径
    out_dir = os.path.join("results", model_generation)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"evaluation_{language}.jsonl")

    results = []
    for idx, base_row in enumerate(gen_vir_iter):
        # 这里不再用 idx 去对齐 gen_main，而是通过 id 映射
        sample_id = base_row.get("id")
        print(f"idx: {idx}, id: {sample_id}")

        # 如果想硬性限制最多 200 条，可以保留这一句；否则可以删掉
        # if idx == 100:
        #     break
        # if idx < 100:
        #     continue

        if sample_id is None:
            print(f"[WARN] 样本缺少 id，跳过 idx={idx}", file=sys.stderr)
            continue

        gen_main_row = gen_main_by_id.get(sample_id)
        if gen_main_row is None:
            print(f"[WARN] 在 main 文件中找不到相同 id 的样本: id={sample_id}，跳过", file=sys.stderr)
            continue
        print(f"main_id: {gen_main_row.get('id')}")

        # 以虚拟侧的这一行作为输出基础
        row_out = dict(base_row)

        # 从数据里拿指标名（这一部分你原来就有）
        metric_en = base_row.get("metric_en")
        metric_zh = base_row.get("metric_zh")

        if metric_en is None and metric_zh is None:
            print(f"[WARN] 样本 id={sample_id} 没有 metric_en/metric_zh 字段，跳过", file=sys.stderr)
            continue

        metric_key = metric_en if language != "zh" else metric_zh

        try:
            # === 关键修改点 2：这里传入 gen_main_row 和 base_row，而不是用 idx 取列表 ===
            prompt = build_prompt_for_metric(
                example_base=base_row,
                metric_key=metric_key,
                character_profile_main=character_profile,
                character_profile_virtual=character_profile_virtual,
                gen_main=gen_main_row,
                gen_virtual=base_row,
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
            if debug:
                print(f"[DEBUG] id={sample_id}, metric={metric_key}, score={score}")
            print(f"score: {score}")

            key_name = metric_en if language != "zh" else metric_zh
            if key_name in row_out:
                row_out[f"{key_name}_score"] = score
            else:
                row_out[key_name] = score

        except Exception as e:
            key_name = metric_en if (metric_en is not None and language != "zh") else (metric_zh or "metric_error")
            row_out[key_name] = -1
            print(f"[ERROR] Failed scoring id={sample_id} metric={metric_key}: {e}", file=sys.stderr)

        results.append(row_out)

    # 写入文件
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
