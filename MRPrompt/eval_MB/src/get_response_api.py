import json
import requests
import os
import time
from tqdm import tqdm

# === 配置部分 ===
with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

API_URL = config.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
API_KEY = config.get("api_key", "")
language = config.get("language", "en")
temperature = config.get("temperature_generation", 0.7)
model_generation = config.get("model_generation", "qwen3-4b")

print(f"Using model_generation: {model_generation}")
print(f"Using language: {language}")
print(f"Using temperature: {temperature}")

output_dir = f'results/{model_generation}'
os.makedirs(output_dir, exist_ok=True)
os.makedirs("results", exist_ok=True)

# === 辅助函数 ===
def concat_messages(conversations, role, system, language="en"):
    history = []
    first_query = system
    if language == "zh":
        if conversations[0]['from'] == role:
            first_response = f"好的！现在我来扮演{role}。" + "我首先发话：" + conversations[0]['value']
        else:
            first_response = f"好的！现在我来扮演{role}。"
    elif language == "en":
        if conversations[0]['from'] == role:
            first_response = f"OK! Now I'll play {role}." + "I will speak first:" + conversations[0]['value']
        else:
            first_response = f"OK! Now I'll play {role}."
    
    history.append({"role": "user", "content": first_query})
    history.append({"role": "assistant", "content": first_response})
    
    for i in range(len(conversations)):
        if conversations[i]['from'] == role:
            if i ==0:
                continue
            else:
                assert conversations[i-1]['from'] != role
                if language == "zh":
                     query = f"{conversations[i-1]['from']}：" + conversations[i-1]['value']
                     response = f"{conversations[i]['from']}：" + conversations[i]['value']
                elif language == "en":
                    query = f"{conversations[i-1]['from']}:" + conversations[i-1]['value']
                    response = f"{conversations[i]['from']}:" + conversations[i]['value']
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": response})
    assert conversations[-1]['from'] != role
    
    if language == "zh":
        query = f"{conversations[-1]['from']}：" + conversations[-1]['value']
    elif language == "en":
        query = f"{conversations[-1]['from']}:" + conversations[-1]['value']

    # print(f"History: {history}")
    # print(f"Final query: {query}")
    return history, query

def make_inputs(context, language="en"):
    dialogues= context.split('\n') 
    inputs = []  
    if language == "zh":
        for dial in dialogues:
            role = dial.split("：")[0]
            dial = "：".join(dial.split("：")[1:])
            inputs.append({"from":role,"value":dial})
    elif language == "en":
        for dial in dialogues:
            role = dial.split(":")[0]
            dial = ":".join(dial.split(":")[1:])
            inputs.append({"from":role,"value":dial})
    return inputs



def append_minimal_error_log(idx, query, log_path=f"results/{model_generation}/error_index_query.jsonl"):
    """只记录索引和具体内容（query），不记录其他错误信息。"""
    entry = {"index": idx, "query": query}
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def get_api_response(messages, query, temperature=0.7):
    """
    调用智增增 API 获取回复。
    - 如果返回 JSON 中包含 "error"，直接返回特殊值 "API_ERROR"（不记录细节）。
    - 正常返回时返回 choices 中的文本。
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model_generation,
        "messages": messages + [{"role": "user", "content": query}],
        "temperature": temperature,
    }

    while True:
        try:
            resp = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=10)
            resp.raise_for_status()
            result = resp.json()

            # 如果返回包含 error 字段，直接通知上层跳过（不写入任何错误细节）
            if isinstance(result, dict) and "error" in result:
                # 返回特殊标识，上层会记录仅 idx 和 query
                return "API_ERROR"

            # 正常结果（兼容 choices 结构）
            if isinstance(result, dict) and "choices" in result and len(result["choices"]) > 0:
                # 兼容不同字段名（有些实现 choices[i]["message"]["content"]）
                choice = result["choices"][0]
                if isinstance(choice, dict):
                    if "message" in choice and "content" in choice["message"]:
                        return choice["message"]["content"]
                    if "text" in choice:
                        return choice["text"]
                # 若结构不完全符合，尝试序列化为字符串返回
                return json.dumps(choice, ensure_ascii=False)

            # 如果到这里说明返回格式异常，抛出 KeyError 触发重试逻辑
            raise KeyError("'choices' not found in response")

        except requests.exceptions.RequestException as e:
            print(f"[ERROR] 网络请求异常: {e}，3秒后重试...")
            time.sleep(3)
        except KeyError as e:
            print(f"[ERROR] 返回格式异常: {e}，3秒后重试...")
            time.sleep(3)
        except Exception as e:
            print(f"[ERROR] 未知异常: {e}，3秒后重试...")
            time.sleep(3)


def get_response_chatglm(data, idx, max_retry=3, language="en"):
    """
    data: 单条样本字典，必须包含 'context' 和 'role'
    idx: 该样本在 datas 中的索引（用于出错时记录）
    返回：成功时返回包含 model_output 的 data；若被 API 判定为敏感词导致跳过，返回 None
    """
    context = data['context']
    role = data['role']
    role_information = role_informations.get(role, "")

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

    elif language == "en":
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

    for attempt in range(max_retry):
        response = get_api_response(messages, query, temperature=temperature)
        # print(f"API response: {response}")
        
        # 如果 API 明确返回 "API_ERROR"（包含 error 字段），按你的要求只记录 index 和 query，然后跳过
        if response == "API_ERROR":
            append_minimal_error_log(idx, query)
            print(f"[SKIP] idx={idx} 因 API 返回 error 被跳过（已记录 index 与 query）。")
            return None

        # 如果拿到文本，检查是否以角色前缀开头
        if response is None:
            print(f"[WARN] idx={idx} 未获得响应，重试 ({attempt+1}/{max_retry})")
            time.sleep(2)
            continue

        resp_text = response.strip()
        if language == "zh":
            if resp_text.startswith(f"{role}：") or resp_text.startswith(f"{role}:"):
                data["model_output"] = resp_text
                return data
        else:
            if resp_text.startswith(f"{role}:"):
                data["model_output"] = resp_text
                return data

        # 若格式不符，继续重试
        print(f"[WARN] idx={idx} 响应格式不合要求，重试 ({attempt+1}/{max_retry})")
        time.sleep(2)

    # 多次失败但不是 API_ERROR 的情况，记录为一般错误（这里可记录更详细，但你要求只在 API error 时记录 index+query）
    print(f"[ERROR] idx={idx} 多次尝试仍未获得合格响应，保留最后一次结果（若有）并继续。")
    data["model_output"] = resp_text if 'resp_text' in locals() else ""
    return data


# === 主程序 ===
with open(f'data/eval/eval_{language}_future.jsonl', 'r', encoding='utf-8') as f:
    datas = [json.loads(line) for line in f]
print(f"load file: data/eval/eval_{language}_future.jsonl (total {len(datas)} records)")

with open(f'data/character/character_profiles_{language}.json', 'r', encoding='utf-8') as f:
    role_informations = json.load(f)

results = []
for idx, data in enumerate(tqdm(datas, desc="Processing records")):
    print(f"Processing record {idx+1}/{len(datas)}: role={data.get('role')}")
    try:
        res = get_response_chatglm(data, idx, language=language)
        if res is not None:
            results.append(res)
        # res is None 表示该条因为 API 返回 error 而被跳过（已在文件中记录 index+query）
    except Exception as e:
        print(f"[ERROR] get_response_chatglm exception at idx={idx}: {e}，跳过该记录")
        # 如果你也希望在这里记录 idx + 原始 context，可以加一行 append_minimal_error_log(idx, data.get('context',''))
        continue

with open(f'{output_dir}/generation_{language}_future.jsonl', 'w', encoding='utf-8') as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"save file: {output_dir}/generation_{language}_future.jsonl")
print(f"完成。若出现 API 检测到敏感词等情况，已将对应的 index 和 query 追加到：results/{model_generation}/error_index_query.jsonl。")
