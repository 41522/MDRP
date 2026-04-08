import json
import os
import time
import argparse
from typing import Dict, Any, Optional

import requests
from tqdm import tqdm


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def call_gpt_41_structured(
    api_url: str,
    api_key: str,
    prompt_system: str,
    prompt_user: str,
    model: str = "gpt-4.1",
    temperature: float = 0.7,
    max_retries: int = 5,
    sleep_between: float = 2.5,
) -> Optional[str]:
    """通用 gpt-4.1 调用（chat/completions 风格）"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": prompt_user},
        ],
        # 如果后端支持 JSON 强制，可以打开这一行：
        # "response_format": {"type": "json_object"},
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(api_url, headers=headers, json=payload, timeout=120)
            if resp.status_code != 200:
                print(f"[WARN] HTTP {resp.status_code}: {resp.text[:200]}")
                last_err = resp.text
            else:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return content.strip()
        except Exception as e:
            last_err = str(e)
            print(f"[ERROR] Request failed (attempt {attempt}): {e}")
        time.sleep(sleep_between)

    print(f"[ERROR] call_gpt_41_structured failed after {max_retries} attempts. last_err={last_err}")
    return None


def build_prompts_for_character(
    name: str,
    summary: str,
    language: str = "zh",
):
    """把情节化 summary 重构为结构化 persona（抽象 + 合并为场景切面）"""

    # ===== 中文版本 =====
    if language == "zh":
        system_prompt = (
            "你是一名人格与故事建模专家，擅长把长篇、情节化的人物描述抽象为可计算、可检索的结构化人格画像。"
            "你将看到某个角色的非结构化长期记忆 summary（包含【角色概览】和多个【场景X】段落），"
            "这些段落已经较为“故事化”，但仍然是自然语言长文本。"
            "你的任务不是简单地逐段重写，而是："
            "  1）识别其中的核心性格维度；"
            "  2）将多段相似情境抽象合并为若干“场景切面（scene facets）”；"
            "  3）输出一个结构化 JSON persona，便于下游模型按“场景切面 + 触发线索”来检索和调用。"
            "请务必输出严格合法的 JSON，不能包含任何解释性文字或 Markdown。"
        )

        user_prompt = f"""
            下面是角色「{name}」的非结构化长期记忆 summary。它已经按【角色概览】和【场景一/二/三…】组织，
            并且在每个场景中包含了较为具体的情节和心理描写。

            【原始 summary】（请先完整阅读）：
            {summary}

            你的任务：在不改变事实与宏观性格走向的前提下，
            将这份“情节化的长期记忆”重构为一个**结构化的人格与场景切面画像**，
            使得同一类情境下的多次表现可以被抽象为一个更稳定的“facet”。

            请输出一个 JSON 对象，键名必须如下（不可增删顶层键）：

            {{
            "{{name}}": {{
                "name": "角色原名（字符串）",
                "Nickname": "角色昵称（如有，否则与 name 相同）",
                "Relationships": "角色主要关系网络(可选)，格式为: [{{'name': '关系人名', 'relationship': '关系描述', 'attitude': '关系态度'}}, ...]",
                "global_summary": "用 1-2 段话概括一生经历与核心人格（可以引用少量关键情节，但要以“抽象总结”为主）",
                "Personality": {{
                    "core_traits": [
                    {{"trait": "特质标签1", "desc": "1-2 句具体说明，结合多个场景给出抽象总结"}},
                    {{"trait": "特质标签2", "desc": "…（建议 4-8 个特质）"}}
                    ],
                    "scene_facets": [
                    {{
                        "title": "场景切面标题，例如：在权威压制下的反抗与失控",
                        "time_scope": ["可选时间标签，例如：早年/中期/晚年；或具体阶段，如：取经前期、被压五行山期间"],
                        "situation": "1-3 句描述这一“场景切面”覆盖的情境类型，可以对应原 summary 中多段相近场景的抽象，如“凡是面对不公正权威时的对抗场面”。",
                        "social_role": ["可选，在该切面下典型的社会身份或关系角色，如：下属、囚徒、弟子、恋人、朋友、领导者"],
                        "emotional_state": "该切面下反复出现的情绪基调（如：愤怒、玩世不恭、压抑、自责、释然等）",
                        "behavior_pattern": "在这类情境中一贯的行为与说话风格（例如：先耍赖后硬刚；嘴上刻薄但行动上护犊子）",
                        "thinking_pattern": "这类情境下的典型思维方式与价值排序（例如：自尊 > 安全；感情 > 道德规范；自由 > 服从等）",
                        "conflict_with_core": "说明该切面表现与核心人格是“基本一致”还是存在“张力/反差”，如有冲突请结合过往经历或外界压力解释原因。",
                        "source_scenes": ["可选：简要列出本切面主要来自原 summary 中哪些【场景X】或关键情节，如：大闹天宫、被镇压于五行山、师徒对峙等"],
                        "cue_phrases": ["若干关键词或短语，代表这个场景切面常见的触发线索，如：被轻视、权威打压、师父受伤、深夜独处、与旧友重逢"]
                    }}
                    // 请给出约 5-8 个 scene_facets。它们不必与原 summary 的【场景一/二/三…】一一对应，
                    // 可以将多段类似场景“纵向合并”为同一切面，也可以将某些特别重要的场景单独成一个切面。
                    ]
                }}
            }}
            }}

            具体要求：
            1. 不要编造与原 summary 明显矛盾的新经历，只在原有基础上做结构化、抽象和**跨场景归纳**；
            2. core_traits 要从多个情节中“向上抽象”，而不是简单拷贝原 summary 里的用词；
            3. scene_facets 要尽量覆盖原文中的主要情境类型，体现“同一核心人格在不同情境下的典型变形”，
               一类情境可以综合若干原【场景X】，重点写“模式”，而不是逐条重复原文；
            4. 如果原 summary 中某些场景只是极端个例，你可以选择将其并入更大的切面，或单独成 facet 但要说明它为何重要；
            5. 输出必须是严格合法的 JSON，只包含上述结构，不要在 JSON 外层再写任何文字。
        """

    # ===== 英文版本 =====
    else:
        system_prompt = (
            "You are an expert in personality and narrative modeling. "
            "You will be given a long, episodic character summary that already contains an [Overview] and several [Scene X] paragraphs. "
            "These paragraphs are story-like and grounded in concrete events. "
            "Your job is **not** to paraphrase them, but to:\n"
            "  (1) identify the underlying stable traits,\n"
            "  (2) cluster similar situations into a small set of scene facets,\n"
            "  (3) output a structured JSON persona that makes those facets explicit for downstream retrieval."
            "Always output valid JSON only, with no extra commentary."
        )

        user_prompt = f"""
            Below is a non-structured, episodic long-term memory summary for the character "{name}".
            It is already organized into [Overview] and [Scene X] sections and describes specific events and emotions.

            [Original summary]:
            {summary}

            Your task is to **abstract and reorganize** this story-like memory into a structured persona with explicit scene facets.
            Do not change the high-level facts or overall personality trajectory, but do merge/summarize across similar scenes
            so that each facet represents a reusable pattern rather than a single isolated event.

            Output JSON of the following shape (do NOT change top-level keys):

            {{
            "{{name}}": {{
                "name": "original name",
                "Nickname": "nickname (if any, else same as name)",
                "Relationships": "major relationship network (optional), format: [{{'name': 'person_name', 'relationship': 'description', 'attitude': 'tone'}}, ...]",
                "global_summary": "1-2 paragraphs summarizing life history and core personality, with a more abstract, bird's-eye view (you may reference a few key episodes).",
                "Personality": {{
                    "core_traits": [
                    {{"trait": "label1", "desc": "1-2 sentence explanation that synthesizes evidence from multiple scenes"}},
                    {{"trait": "label2", "desc": "… (aim for ~4-8 traits in total)"}}
                    ],
                    "scene_facets": [
                    {{

                        "scene_id": "scene_1",
                        "title": "short facet title, e.g., Defiance under oppressive authority",
                        "time_scope": ["optional time tags, e.g. early_life, mid_journey, post_war"],
                        "situation": "1-3 sentences describing the *type* of situations covered by this facet, possibly aggregating several scenes (e.g., 'whenever he faces unjust authority figures...').",
                        "social_role": ["optional, typical roles in this facet, e.g. subordinate, prisoner, disciple, lover, comrade, leader"],
                        "emotional_state": "dominant recurring emotions in this facet (anger, numbness, playful sarcasm, guilt, etc.)",
                        "behavior_pattern": "typical behaviour and speech style in such situations (e.g., first jokes and provokes, then erupts into violence).",
                        "thinking_pattern": "characteristic reasoning and value priorities in this facet (e.g., pride > safety; loyalty > rules; freedom > obedience).",
                        "conflict_with_core": "explain whether this facet is aligned with or in tension with the core traits, and if in tension, why (link to past trauma, social pressure, etc.).",
                        "source_scenes": ["optional: briefly name or describe which original [Scene X] sections or key episodes this facet mainly summarizes."],
                        "cue_phrases": ["a few keywords or phrases that would plausibly trigger this facet, e.g., being underestimated, authority crackdowns, mentor in danger, lonely nights, reunion with old friends"]
                    }}
                    // produce about 5-8 scene_facets. They do NOT need to map 1:1 to the original [Scene 1/2/3...];
                    // you may merge multiple similar scenes into one facet, and single out especially important scenes as their own facet.
                    ]
                }}
            }}
            }}

            Rules:
            1. Stay faithful to the original summary; do not invent major life events that contradict it, but you may infer reasonable details when abstracting;
            2. core_traits should be genuine abstractions that draw on multiple episodes, not mere copies of wording from the summary;
            3. scene_facets should cover the main situational patterns in the summary and highlight how the same core persona manifests differently across contexts;
            4. If some scenes are extreme outliers, you may either merge them into an existing facet (with a note) or dedicate a separate facet and explain why it matters;
            5. Output only valid JSON, nothing outside the JSON object.
        """

    return system_prompt, user_prompt


def redesign_profiles(
    input_path: str,
    output_path: str,
    language: str,
    config_path: str = "config.json",
    model: str = "gpt-4.1",
    sleep_time: float = 2.5,
):
    cfg = load_config(config_path)
    api_url = cfg.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
    api_key = cfg.get("api_key", "")

    if not api_key:
        raise ValueError("config.json 中缺少 api_key 字段")

    with open(input_path, "r", encoding="utf-8") as f:
        profiles_raw: Dict[str, Any] = json.load(f)

    redesigned: Dict[str, Any] = {}

    count = 0
    for name, summary in tqdm(profiles_raw.items(), desc="Redesigning character profiles"):

        # count += 1
        # if count == 2:
        #     break

        time.sleep(sleep_time)
        if not isinstance(summary, str):
            print(f"[WARN] {name} 的 summary 不是字符串，跳过。")
            continue

        sys_prompt, user_prompt = build_prompts_for_character(name, summary, language)

        raw_output = call_gpt_41_structured(
            api_url=api_url,
            api_key=api_key,
            prompt_system=sys_prompt,
            prompt_user=user_prompt,
            model=model,
            temperature=0.7,
            max_retries=5,
            sleep_between=sleep_time,
        )

        if not raw_output:
            print(f"[WARN] {name} 调用失败，跳过。")
            continue

        # 尝试解析 JSON
        try:
            parsed = json.loads(raw_output)
        except json.JSONDecodeError:
            # 容错：截取第一个 { 到 最后一个 }
            try:
                start = raw_output.find("{")
                end = raw_output.rfind("}")
                json_text = raw_output[start : end + 1]
                parsed = json.loads(json_text)
            except Exception as e:
                print(f"[ERROR] {name} JSON 解析失败：{e}")
                continue

        # 期望结构是 { name: { ... } }
        if name not in parsed:
            # 有些模型可能改了 key 名，这里做个兜底：取第一个 key
            k = list(parsed.keys())[0]
            print(f"[WARN] 角色名 key 不匹配：期望 {name}，实际 {k}，使用期望 key。")
            redesigned[name] = parsed[k]
        else:
            redesigned[name] = parsed[name]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(redesigned, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 重设计完成，共处理 {len(redesigned)} 个角色。")
    print(f"输出文件：{output_path}")


def main():
    parser = argparse.ArgumentParser(description="Redesign non-structured character profiles into structured facet personas.")
    parser.add_argument("--input", required=True, help="输入 persona 文件，例如 data/character/character_profiles_zh.json")
    parser.add_argument("--output", required=True, help="输出结构化 persona 文件，例如 data/character/character_profiles_zh_structured.json")
    parser.add_argument("--language", default="zh", choices=["zh", "en"], help="persona 所用语言（影响提示词文案）")
    parser.add_argument("--config", default="config.json", help="包含 base_url / api_key 的配置文件路径")
    parser.add_argument("--model", default="gpt-4.1", help="智增增后端使用的模型名称")
    parser.add_argument("--sleep", type=float, default=2.5, help="每个请求之间的休眠秒数，用于防止 QPS 过高")
    args = parser.parse_args()

    redesign_profiles(
        input_path=args.input,
        output_path=args.output,
        language=args.language,
        config_path=args.config,
        model=args.model,
        sleep_time=args.sleep,
    )


if __name__ == "__main__":
    main()
