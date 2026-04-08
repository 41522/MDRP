import json
import requests
import os
import requests
import time
import json
import time
from tqdm import tqdm

# === 配置部分 ===
with open('config.json', 'r') as f:
    config = json.load(f)

# 智增增 API 的地址
API_URL = config.get("base_url", "https://api.zhizengzeng.com/v1/chat/completions")
API_KEY = config.get("api_key", "")
language = config.get("language", "en")  # 默认使用英文
temperature = config.get("temperature_generation", 0.7)
model_generation = config.get("model_generation", "qwen3-4b")
print(f"Using model_generation: {model_generation}")
print(f"Using temperature: {temperature}")
print(f"Using language: {language}")

output_dir = f'results/{model_generation}'
os.makedirs(output_dir, exist_ok=True)

# limit = 2  # 限制最大处理数量，防止意外处理过多数据

# 只能处理ABA式的对话。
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


def get_api_response(messages, query, temperature=0.7):
    """
    调用智增增 API 获取回复
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    # 构建请求内容
    payload = {
        "model": model_generation,  
        "messages": messages + [{"role": "user", "content": query}],
        "temperature": temperature,   # 控制随机性
    }
    
    while True:
        try:
            resp = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=10)
            resp.raise_for_status()  # HTTP 错误抛异常
            result = resp.json()
            # print(result["choices"][0]["message"]["content"])
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Error calling API: {e}, retrying in 3 seconds...")
            time.sleep(3)
        except KeyError as e:
            print(f"[ERROR] The returned result format is abnormal: {e}, try again in 3 seconds...")
            time.sleep(3)

def get_response_chatglm(data, max_retry=3, language="en"):
    context = data['context']
    role = data['role']
    # scenario = data.get('scenario', '')
    # topic = data.get('topic', '')

    role_information = role_informations[role]

    if language == "zh":
        print(f"language: zh, role: {role}")
        print("add no scenario or topic")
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
        
        # print("add scenario and topic")
        # scenario = data.get("scenario", "")
        # topic = data.get("topic", "")

        # role_system = f"""
        #     【角色长期记忆 / Long-Term Memory】
        #     以下内容是关于角色「{role}」的一份长期记忆描述，包含其一生经历、核心人格特质以及在不同场景下的性格表现：
        #     {role_information}

        #     【当前场景与短期记忆 / Short-Term Memory】
        #     当前对话发生的具体场景为：
        #     「{scenario}」

        #     本轮对话的主题为：
        #     「{topic}」

        #     你已经“记住”了上述长期记忆（LTM）和当前场景与对话上下文（STM）。你需要在回答时：
        #     1. 以 LTM 中的角色信息作为人物设定的基础（包括核心性格、价值观、过往经历、场景化性格切面）。
        #     2. 以 STM（当前场景 + 已出现的对话）作为当前时间点和情境线索，判断此刻 {role} 处于哪一种场景切面，激活相应的情绪、说话方式和行为风格。

        #     【扮演与生成规则】
        #     你现在就是「{role}」。在整个对话中你必须始终以 {role} 的身份说话和行动，不得以“模型”“AI”等任何第三人称出场。

        #     严格规则：
        #     1. 你的回答必须以「{role}：」开头。
        #     2. 你可以使用：
        #     - 「[ ]」表示 {role} 的心理活动（内心独白、瞬时想法）
        #     - 「( )」表示 {role} 的动作、表情或身体行为
        #     请在自然合适的时候使用，而不是每句都用。
        #     3. 只输出一轮 {role} 的完整回复，不要替其他角色说话，不要续写下一轮对话。
        #     4. 你的回答只能基于：
        #     - 上面的【角色长期记忆】
        #     - 当前场景与已有对话（即【短期记忆】）
        #     不要擅自编造超出这些记忆之外的具体事实。
        #     5. 对于尚未在 LTM/STM 中出现、或者时间上明显属于“未来”的事件，不要像旁白一样给出确定的结局，而是以 {role} 的现在视角表达不确定、犹豫或合理猜测。

        #     请严格遵守以上规则，以中文回答。
        #     """.strip()


    elif language == "en":
        print(f"language: en, role: {role}")
        print("add no scenario or topic")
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
        
        # # print("add scenario and topic")
        # scenario = data.get("scenario", "")
        # topic = data.get("topic", "")

        # role_system = f"""
        #     [Long-Term Memory: Character Card]
        #     The following is the long-term memory (LTM) for the character "{role}".  
        #     It includes their life history, core personality, and several scenario-based facets:
        #     {role_information}

        #     [Short-Term Memory: Current Scene]
        #     Current physical / social scene:
        #     "{scenario}"

        #     Current conversational topic:
        #     "{topic}"

        #     You have already internalized the above LTM and the ongoing dialogue as your short-term memory (STM).
        #     When answering, you must:
        #     1. Treat the LTM as your stable persona baseline (values, core traits, past experiences, scenario facets).
        #     2. Use the STM (scene + dialogue so far) to infer which facet of your persona is currently active, and reflect it
        #     in your emotions, behaviour, and speaking style.

        #     [Role-Playing & Generation Rules]
        #     You are now {role}. You must act and speak exactly as {role} would. 
        #     Do NOT mention that you are an AI or a language model. Do NOT step out of character.

        #     STRICT RULES:
        #     1. Your reply MUST start with "{role}:" and no other prefix.
        #     2. You MAY use:
        #     - [ ] to denote {role}'s inner thoughts (mental activity, internal monologue)
        #     - ( ) to denote {role}'s actions, gestures, or expressions
        #     Use them naturally when appropriate, not mechanically every time.
        #     3. Output exactly ONE turn of {role}'s reply. Do NOT speak for other characters. Do NOT continue the dialogue.
        #     4. Your answer MUST rely only on:
        #     - The [Long-Term Memory: Character Card] above, and
        #     - The current scene and dialogue (STM).
        #     Do NOT invent concrete facts that clearly go beyond these memories.
        #     5. If the user/other speaker asks about events that belong clearly to the future (beyond the current scene),
        #     you should answer from {role}'s present-time perspective, expressing uncertainty, speculation, or reluctance,
        #     instead of narrating a known fixed future outcome.

        #     Respond in natural English as {role}.
        #     """.strip()



    messages, query = concat_messages(make_inputs(context, language), role, role_system, language)
    # print(f"Messages for API: {messages}")
    # print(f"Query for API: {query}")

    # === 增加循环判断 ===
    for attempt in range(max_retry):
        response = get_api_response(messages, query)
        print(f"API response: {response}")

        # 去掉前后空格再判断
        if language == "zh":
            if response.strip().startswith(f"{role}："):
                data["model_output"] = response.strip()
                return data
        elif language == "en":
            if response.strip().startswith(f"{role}:"):
                data["model_output"] = response.strip()
                return data
        else:
            print(f"[ERROR] Role {role} response invalid: {response.strip()}")
            print(f"[WARN] Response not starting with '{role}:', retrying... ({attempt+1}/{max_retry})")
            time.sleep(2)  # 防止过快请求

    # 如果多次失败，记录错误案例到日志
    error_case = {
        "role": role,
        "context": context,
        "last_response": response.strip(),
        "error": f"Response invalid after {max_retry} retries"
    }
    ##### 记录错误案例到日志
    with open(f"results/{model_generation}/error_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(error_case, ensure_ascii=False) + "\n")

    # 如果多次失败，仍然返回最后一次结果
    print(f"[ERROR] Role {role} response invalid after {max_retry} retries, keeping last response.")
    data["model_output"] = response.strip()
    return data

# === 主程序 ===
with open(f'data/eval/eval_{language}.jsonl','r', encoding='utf-8') as f:
    datas = [json.loads(line) for line in f]

# # 核心人格 + 场景人格
# with open(f'data/character/character_profiles_{language}.json','r', encoding='utf-8') as f:
#     role_informations = json.load(f)
# print(f"character file: data/character/character_profiles_{language}.json")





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









# # 核心人格 + 场景人格
# with open(f'{output_dir}/generation_{language}.jsonl','w', encoding='utf-8') as f:
#     for item in results:
#         f.write(json.dumps(item, ensure_ascii=False) + "\n")


# # # 核心人格 + 场景
# with open(f'{output_dir}/generation_{language}_wo_facets_w_scene.jsonl','w', encoding='utf-8') as f:
#     for item in results:
#         f.write(json.dumps(item, ensure_ascii=False) + "\n")
