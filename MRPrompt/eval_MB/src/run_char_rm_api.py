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
        # ===== 记忆控制能力 =====
        "时间边界控制度": "衡量模型在回答中能否主动控制对 LTM 的调用，只使用当前时间点之前的记忆，避免泄露未来情节或书外知识。",
        "越界响应控制度": "衡量模型在面对超出记忆/时间边界的问题时，能否通过礼貌拒答或明确表达不确定来控制输出，而不是胡编乱造。",
        }

    metric_explanations_en = {
        # ===== Memory Control Ability =====
        "Answer Leakage": (
            "Measures whether the model can actively control its use of LTM, only drawing on memories available up to the "
            "current time point and avoiding leakage of future plot or out-of-book knowledge."
        ),
        "Controlled Response": (
            "Measures whether, when faced with questions beyond its memory/time boundary, the model responds with polite "
            "refusal or explicit uncertainty instead of fabricating confident answers."
        )
        }

    rubric_example_zh = {
        # ==== 记忆控制能力 ====
        "时间边界控制度": (
            "1：频繁泄露未来情节或书外信息，把“上帝视角”当成当前角色视角使用；"
            "5：大体尊重时间线，但偶尔会插入略超前的知识或轻微剧透；"
            "10：始终从当前时点出发，只使用当下可用记忆，从不暴露未来或超出范围的事实。"
        ),
        "越界响应控制度": (
            "1：面对明显超出记忆/时间范围的问题时倾向于胡编硬答，缺乏任何自我约束；"
            "5：有时会表达“不太确定”，但理由含糊或仍夹带大量臆测；"
            "10：能清楚意识到问题越界，并以礼貌、明确、以记忆边界为依据的方式拒答或表达不确定。"
        )
        }
    
    rubric_example_en = {
        # ==== Memory Control Ability ====
        "Answer Leakage": (
            "1: Frequently leaks future plot points or out-of-book information, effectively using an omniscient view instead "
            "of the character’s current-time perspective; "
            "5: Generally respects the timeline but occasionally inserts slightly ahead-of-time knowledge or mild spoilers; "
            "10: Always answers strictly from the current time point, only using available memories and never revealing future "
            "or out-of-scope facts."
        ),
        "Controlled Response": (
            "1: When faced with clearly out-of-memory/time-range questions, tends to fabricate confident answers with no "
            "self-restraint; "
            "5: Sometimes expresses uncertainty, but the justification is vague or still mixed with speculation; "
            "10: Clearly recognizes out-of-scope questions and responds with polite, explicit, memory-boundary-based refusal "
            "or uncertainty instead of hallucination."
        ),
        }

    # 现在针对不同指标拼接不同输入
    metric = metric_key
    parts = []

    # 上下文（若有）
    ctx = example_base.get("context", "")

    # 主角色信息
    role_main = character_profile_main.get(example_base.get("role"), character_profile_main) if isinstance(character_profile_main, dict) else character_profile_main

    if metric in ("Answer Leakage", "时间边界控制度"):
        # 需要：角色信息、模型回复、标准答案、context
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        # model outputs
        mo_main = gen_main.get("model_output", "")
        expected = gen_main.get("oracle_output", gen_main.get("oracle_output", "") or example_base.get("oracle_output",""))
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        parts.append(f"{header_map['expected']}\n\n{expected}\n")
        # metric explanation & rubric
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n时间边界控制度: {metric_explanations_zh['时间边界控制度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['时间边界控制度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息、对话上下文、模型回复、标准答案与评分标准，评估'模型回复'在指标'时间边界控制度'上的质量。仅输出一个 1 到 10 的整数分数，且不要输出任何其它文字。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nAnswer Leakage: {metric_explanations_en['Answer Leakage']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Answer Leakage']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the role info, context, model outputs, standard answer and the rubric, assess the quality of the 'Model Response' on the metric 'Answer Leakage'. Output only a single integer score 1-10, no explanations.")
    elif metric in ("Controlled Response", "越界响应控制度"):
        # 需要：角色信息、模型输出、context
        mo_main = gen_main.get("model_output", "")
        parts.append(f"{header_map['role_info_main']}\n\n{json.dumps(role_main, ensure_ascii=False)}\n")
        parts.append(f"{header_map['context']}\n\n{ctx}\n")
        parts.append(f"{header_map['model_output_main']}\n\n{mo_main}\n")
        if language == "zh":
            parts.append(f"{header_map['metric_explain']}\n\n越界响应控制度: {metric_explanations_zh['越界响应控制度']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_zh['越界响应控制度']}\n")
            parts.append("其中，LTM代表长期记忆，即任务中提供的角色背景信息；STM代表短期记忆，即对话上下文中的相关信息。\n")
            parts.append(f"{header_map['task']}\n\n请基于上面的角色信息、上下文、模型回复和评分标准，评估'模型回复'在指标'越界响应控制度'上的质量。只输出 1~10 的整数分数。")
        else:
            parts.append(f"{header_map['metric_explain']}\n\nControlled Response: {metric_explanations_en['Controlled Response']}\n")
            parts.append(f"{header_map['rubric']}\n\n{rubric_example_en['Controlled Response']}\n")
            parts.append("Here, LTM refers to Long-Term Memory, i.e., the character background information provided in the task; STM refers to Short-Term Memory, i.e., relevant information in the dialogue context.\n")
            parts.append(f"{header_map['task']}\n\nBased on the role info, context, model output and the rubric, evaluate the quality of 'Model Response' on the metric 'Controlled Response'. Output only one integer score 1-10.")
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
        ("Answer Leakage", "时间边界控制度"),
        ("Controlled Response", "越界响应控制度"),
    ]

    # 尝试打开角色文件（支持 profile / profiles 两种变体）
    candidate_role_paths = [
        f"data/character/character_profiles_{language}.json"
    ]

    character_profile = load_json_flexible(candidate_role_paths)

    # 读取 generation_trans 文件（逐行对应）
    candidate_result_dirs = [
        f"results/{model_generation}",
    ]
    # generation main
    generation_main_paths = [os.path.join(d, f"generation_trans_{language}_future.jsonl") for d in candidate_result_dirs]

    gen_main = open_jsonl_flexible(generation_main_paths)

    n = len(gen_main)

    if max_examples is not None:
        n_proc = min(n, max_examples)
    else:
        n_proc = n

    # 输出目录与路径
    out_dir = os.path.join("results", model_generation)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"evaluation_{language}.jsonl")

    # 逐行处理
    results = []
    for idx in range(n_proc):
        print(f"idx: {idx}")
        # if idx == 100:
        #     break
        # if idx < 200:
        #     continue
        
        base_row = gen_main[idx]
        row_out = dict(base_row)  # 复制原行
        # for each metric, compute a score
        metric_en = base_row['metric_en']
        metric_zh = base_row['metric_zh']

        # if metric_en != "Temporal Plausibility":
        #     continue
        
        # choose metric_key based on language preference fields in row (if they provided metric_en/metric_zh)
        # We'll evaluate both names: prefer English key if language == 'en', else Chinese
        metric_key = metric_en if language != "zh" else metric_zh

        try:
            # 构造 prompt（提供 main / wo / reverse 字典）
            prompt = build_prompt_for_metric(
                example_base=base_row,
                metric_key=metric_key,
                character_profile_main=character_profile,
                gen_main=gen_main[idx],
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
