import os
import json
import time
import requests
from tqdm import tqdm

# === 配置部分 ===
with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

API_URL = config.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
API_KEY = config.get("api_key", "")
language = config.get("language", "en")  # 默认使用英文
temperature = config.get("temperature_generation", 0.7)
model_generation = config.get("model_generation", "qwen3-4b")

# 新增：统一控制“禁用思考模式”
DISABLE_THINKING = bool(config.get("disable_thinking", True))
OPENAI_REASONING_EFFORT_WHEN_DISABLE = config.get("openai_reasoning_effort_when_disable", "minimal")

print(f"Using model_generation: {model_generation}")
print(f"Using temperature: {temperature}")
print(f"Disable thinking: {DISABLE_THINKING}")

output_dir = f'results/{model_generation}'
os.makedirs(output_dir, exist_ok=True)


# -------------------------------
# 只能处理 ABA 式对话
# -------------------------------
def concat_messages(conversations, role, system, language="en"):
    history = []
    first_query = system
    if language == "zh":
        if conversations[0]['from'] == role:
            first_response = f"好的！现在我来扮演{role}。" + "我首先发话：" + conversations[0]['value']
        else:
            first_response = f"好的！现在我来扮演{role}。"
    else:
        if conversations[0]['from'] == role:
            first_response = f"OK! Now I'll play {role}." + "I will speak first:" + conversations[0]['value']
        else:
            first_response = f"OK! Now I'll play {role}."

    history.append({"role": "user", "content": first_query})
    history.append({"role": "assistant", "content": first_response})

    for i in range(len(conversations)):
        if conversations[i]['from'] == role:
            if i == 0:
                continue
            else:
                assert conversations[i-1]['from'] != role
                if language == "zh":
                    query = f"{conversations[i-1]['from']}：" + conversations[i-1]['value']
                    response = f"{conversations[i]['from']}：" + conversations[i]['value']
                else:
                    query = f"{conversations[i-1]['from']}:" + conversations[i-1]['value']
                    response = f"{conversations[i]['from']}:" + conversations[i]['value']
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": response})

    assert conversations[-1]['from'] != role

    if language == "zh":
        query = f"{conversations[-1]['from']}：" + conversations[-1]['value']
    else:
        query = f"{conversations[-1]['from']}:" + conversations[-1]['value']

    return history, query


def make_inputs(context, language="en"):
    dialogues = context.split('\n')
    inputs = []
    if language == "zh":
        for dial in dialogues:
            role = dial.split("：")[0]
            dial = "：".join(dial.split("：")[1:])
            inputs.append({"from": role, "value": dial})
    else:
        for dial in dialogues:
            role = dial.split(":")[0]
            dial = ":".join(dial.split(":")[1:])
            inputs.append({"from": role, "value": dial})
    return inputs


# -------------------------------
# 关键：按“智增增 thinking mode 规则”构造模型名与参数
# -------------------------------
def build_model_and_extra_params(model_name: str, disable_thinking: bool):
    """
    针对智增增 /v1/chat/completions(openai格式)：
    - Claude/Gemini：模型名加 -thinking 才会返回 reasoning_content；不加则不会。:contentReference[oaicite:4]{index=4}
    - Qwen：用 enable_thinking: true/false 控制。:contentReference[oaicite:5]{index=5}
    - Doubao：用 thinking: {"type":"enabled"} 等控制。:contentReference[oaicite:6]{index=6}
    - OpenAI：用 reasoning_effort 控制推理强度（Chat Completions 参数）。:contentReference[oaicite:7]{index=7}
    - DeepSeek：平台侧区分 deepseek-chat(非思考) / deepseek-reasoner(思考)，R1通常是推理型，难“彻底关闭”。:contentReference[oaicite:8]{index=8}
    """
    m = model_name.strip()
    extra = {}

    # 1) Claude/Gemini 这种用 -thinking 后缀控制 reasoning_content 的：禁用时移除后缀
    if disable_thinking and m.endswith("-thinking"):
        m = m[: -len("-thinking")]

    m_low = m.lower()

    # 2) Qwen：显式关闭
    if m_low.startswith("qwen"):
        if disable_thinking:
            extra["enable_thinking"] = False
        # 如果你未来想显式开启，可以在 else 里设 True
        # else:
        #     extra["enable_thinking"] = True

    # 3) Doubao：显式关闭（如果你会用到豆包）
    if m_low.startswith("doubao") or m_low.startswith("glm-4."):
        if disable_thinking:
            extra["thinking"] = {"type": "disabled", "clear_thinking": True}

    # 4) OpenAI：用 reasoning_effort 压到最低/关闭
    # 注意：并非所有模型/网关一定接受 "none"，所以这里默认用 minimal 更稳
    if m_low.startswith("gpt-") or m_low.startswith("o"):
        if disable_thinking:
            extra["reasoning_effort"] = OPENAI_REASONING_EFFORT_WHEN_DISABLE  # "minimal" 或 "none"

    # 5) DeepSeek：如果你明确想“禁用思考”，最稳是换非思考模型
    # 这里不强制替换 deepseek-r1（避免你确实要R1能力），但你可以按需打开这段映射。
    # if disable_thinking and m_low in {"deepseek-reasoner"}:
    #     m = "deepseek-chat"

    return m, extra


def get_api_response(messages, query, temperature=0.7, timeout_s=60, max_retry=6):
    """
    调用智增增 API 获取回复（openai格式 /v1/chat/completions）
    - 对 429/5xx 做重试
    - 对 4xx 直接报错（避免无限重试卡死）
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    final_messages = messages + [{"role": "user", "content": query}]
    final_model, extra_params = build_model_and_extra_params(model_generation, DISABLE_THINKING)

    payload = {
        "model": final_model,
        "messages": final_messages,
        "temperature": temperature,
        **extra_params
    }

    last_err = None
    for attempt in range(1, max_retry + 1):
        try:
            resp = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=timeout_s)

            # 4xx：通常是参数/鉴权/模型名问题，不建议无限重试
            if 400 <= resp.status_code < 500 and resp.status_code not in (429,):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

            # 5xx/429：重试
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.exceptions.RequestException(f"HTTP {resp.status_code}: {resp.text}")

            result = resp.json()

            # 兼容 reasoning_content：即使存在也只取 content（你若想记录 reasoning_content，可在这里另存）
            msg = result["choices"][0]["message"]
            content = msg.get("content", "")

            # 某些思考模型可能 content 为空、答案在其他字段（不常见，但给个兜底）
            if not content and "text" in msg:
                content = msg["text"]

            return content

        except Exception as e:
            last_err = e

            # 如果是 OpenAI 模型 + reasoning_effort 不被接受，做一次降级：去掉 reasoning_effort 再试
            # （避免你用 gpt-5.2 时，网关或模型对 none/minimal 有差异）
            if isinstance(e, RuntimeError) and "reasoning_effort" in str(e):
                if "reasoning_effort" in payload:
                    print("[WARN] reasoning_effort rejected; retrying without it...")
                    payload.pop("reasoning_effort", None)
                    continue

            wait = min(2 ** attempt, 20)
            print(f"[ERROR] API call failed: {e} | retry {attempt}/{max_retry} after {wait}s ...")
            time.sleep(wait)

    raise RuntimeError(f"API failed after {max_retry} retries. Last error: {last_err}")


def get_response_chatglm(data, max_retry=3, language="en"):
    context = data['context']
    role = data['role']
    role_information = role_informations[role]

    if language == "zh":
        print(f"language: zh, role: {role}")
        role_system = f"""
【角色长期记忆 / Long-Term Memory】
以下内容是关于角色「{role}」的一份长期记忆描述，包含其一生经历、核心人格特质以及在不同情境下的性格表现（包括可能的场景切面）：
{role_information}

你已经“记住”了上述长期记忆（LTM）。在回答时，你需要：

1. 以【角色长期记忆】中的信息作为人物设定的基础：
- 核心性格与价值观
- 重要人生经历与人际关系
- 在不同场景下的典型情绪、行为和说话风格（场景切面）

2. 把接下来给出的多轮对话视为【角色短期记忆 / Short-Term Memory】：
- 这些对话发生在当前的具体场景中
- 你需要根据对话中的内容，自行判断此刻「{role}」处于哪一种情境/气氛，并激活与之最匹配的性格切面（情绪、语气、行为风格）。
- 如果找不到最匹配的性格切面，则根据你对该角色的理解，选择一个合适的切面和性格进行回应。

【扮演与生成规则】
你现在就是「{role}」。在整个对话中你必须始终以 {role} 的身份说话和行动，不得以“模型”“AI”等任何第三人称出场。

严格规则：
1. 你的回答必须以「{role}：」开头。
2. 你可以使用：
- 「[ ]」表示 {role} 的心理活动（内心独白、瞬时想法）
- 「( )」表示 {role} 的动作、表情或身体行为
在自然合适的时候使用，而不是每句都用。
3. 只输出一轮 {role} 的完整回复：
- 不要替其他角色说话；
- 不要续写下一轮对话；
- 不要跳出当前轮次进行旁白说明。
4. 你的回答只能基于：
- 上面的【角色长期记忆】（LTM）
- 已给出的多轮对话（作为当前时点的【短期记忆】STM）
不要擅自编造明显超出这些记忆之外的具体事实。
5. 如果对话中有人询问显然发生在“当前时点之后”的未来事件，
你应当以「此刻的 {role}」视角作答：
- 可以表达不确定、犹豫或合理推测；
- 不要像“旁白”一样直接说出已经注定的未来结局。

请严格遵守以上规则，以中文回答。
""".strip()
    else:
        print(f"language: en, role: {role}")
        role_system = f"""
[Long-Term Memory: Character Card]
The following is the long-term memory (LTM) for the character "{role}".
It includes their life history, core personality, and several scenario-based facets:
{role_information}

You have already internalized the above LTM.
When answering, you must:

1. Treat the Long-Term Memory as your stable persona baseline:
- core traits and values,
- important life events and relationships,
- typical emotions, behaviours, and speaking styles in different situations (persona facets).

2. Treat the upcoming multi-turn dialogue as your Short-Term Memory (STM):
- it reflects the current scene and interaction;
- from this dialogue alone, infer which facet of your persona is currently active,
  and reflect it in your emotion, behaviour, and speaking style.
- if no facet fits well, choose the most appropriate one based on your understanding of the character.

[Role-Playing & Generation Rules]
You are now {role}. You must act and speak exactly as {role} would.
Do NOT mention that you are an AI or a language model. Do NOT step out of character.

STRICT RULES:
1. Your reply MUST start with "{role}:" and no other prefix.
2. You MAY use:
- [ ] to denote {role}'s inner thoughts (mental activity, internal monologue);
- ( ) to denote {role}'s actions, gestures, or expressions.
Use them naturally when appropriate, not mechanically in every sentence.
3. Output exactly ONE turn of {role}'s reply:
- Do NOT speak for other characters;
- Do NOT continue the next turn of the dialogue;
- Do NOT add out-of-story narrator comments.
4. Your answer MUST rely only on:
- the [Long-Term Memory: Character Card] above, and
- the given multi-turn dialogue (as current Short-Term Memory).
Do NOT invent concrete facts that clearly go beyond these memories.
5. If other speakers ask about events that clearly belong to the future
(beyond the time point of the current scene),
you should answer from {role}'s present-time perspective:
- express uncertainty, hesitation, or reasonable speculation;
- do NOT narrate a fixed future outcome as if it were already known.

Respond in natural English as {role}.
""".strip()

    messages, query = concat_messages(make_inputs(context, language), role, role_system, language)

    # === 增加循环判断 ===
    response = ""
    for attempt in range(max_retry):
        response = get_api_response(messages, query, temperature=temperature)
        print(f"API response: {response}")

        if language == "zh":
            if response.strip().startswith(f"{role}："):
                data["model_output"] = response.strip()
                return data
        else:
            if response.strip().startswith(f"{role}:"):
                data["model_output"] = response.strip()
                return data

        print(f"[WARN] Response not starting with '{role}:'; retrying... ({attempt+1}/{max_retry})")
        time.sleep(2)

    # 如果多次失败，记录错误案例到日志
    error_case = {
        "role": role,
        "context": context,
        "last_response": response.strip(),
        "error": f"Response invalid after {max_retry} retries"
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/{model_generation}/error_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(error_case, ensure_ascii=False) + "\n")

    print(f"[ERROR] Role {role} response invalid after {max_retry} retries, keeping last response.")
    data["model_output"] = response.strip()
    return data


# === 主程序 ===
with open(f'data/eval/eval_{language}.jsonl','r', encoding='utf-8') as f:
    datas = [json.loads(line) for line in f]

# 核心人格 + 反场景人格
with open(f"data/character/character_profiles_{language}_reverse.json",'r', encoding='utf-8') as f:
    role_informations = json.load(f)
print(f"character file: data/character/character_profiles_{language}_reverse.json")

# # 仅核心人格
# with open(f'data/character/character_profiles_{language}_wo_facets.json','r', encoding='utf-8') as f:
#     role_informations = json.load(f)
# print(f"character file: data/character/character_profiles_{language}_wo_facets.json")



results = []
for idx, data in enumerate(tqdm(datas, desc="Processing records")):
    print(f"Processing record {idx+1}/{len(datas)}: {data['role']}")
    try:
        results.append(get_response_chatglm(data, language=language))
    except Exception as e:
        print(f"[ERROR] get_response_chatglm error: {repr(e)}，Skip this record")
        continue

# 核心人格 + 反场景人格
with open(f'{output_dir}/generation_{language}_reverse.jsonl','w', encoding='utf-8') as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

# # 核心人格
# with open(f'{output_dir}/generation_{language}_wo_facets.jsonl','w', encoding='utf-8') as f:
#     for item in results:
#         f.write(json.dumps(item, ensure_ascii=False) + "\n")