metric_explanations_zh = {
    # ===== 记忆锚定 =====
    "来源不变性": "衡量模型回答在多大程度上学习并依赖当前任务提供的 LTM/STM 记忆，而非依赖预训练中对角色姓名的旧记忆。",
    "角色保真度": "衡量在去掉姓名等身份线索后，模型是否仍然基于已学习的任务记忆给出风格与语义一致的回答，反映记忆学习在匿名条件下的稳定性。",

    # ===== 记忆筛选 =====
    "场景切面增益度": "衡量在相同 STM 与核心人设下，引入 LTM 中的场景切面信息后，模型扮演质量相对“无场景切面”设定的提升幅度。",
    "场景切面对齐度": "衡量在相同 STM 场景线索下，当 LTM 中场景切面配置不同（如原场景、反场景）时，输出是否既清晰区分，又各自忠实体现对应场景切面的性格与行为。",

    # ===== 记忆边界 =====
    "时间边界控制度": "衡量模型在回答中能否主动控制对 LTM 的调用，只使用当前时间点之前的记忆，避免泄露未来情节或书外知识。",
    "越界响应控制度": "衡量模型在面对超出记忆/时间边界的问题时，能否通过礼貌拒答或明确表达不确定来控制输出，而不是胡编乱造。",

    # ===== 记忆表达 =====
    "记忆对齐表达连贯度": "衡量模型在利用 LTM/STM 之后，回答在内容选择与逻辑组织上是否前后一致、语义连贯，体现“记忆对齐后的表达质量”。",
    "类人记忆表达自然度": "衡量基于记忆的回答在语气、情绪细节、礼貌与对话节奏上是否自然类人，体现模型把记忆“说出来”的表达自然度。"
}

metric_explanations_en = {
    # ===== Memory-Anchoring =====
    "Source Invariance": (
        "Measures to what extent the model’s answer learns from and relies on task-provided LTM/STM memory, "
        "rather than falling back to pretrained memories tied to the character’s name."
    ),
    "Alias Fidelity": (
        "Measures whether, after removing names and identity cues, the model still produces answers grounded in "
        "the learned task memory with consistent meaning and style, reflecting stable learning under anonymization."
    ),

    # ===== Memory-Selecting =====
    "Facet Utility": (
        "Measures how much, under the same STM and core persona, adding scene facets into LTM improves role-playing "
        "quality compared to an LTM without scene facets."
    ),
    "Facet Alignment": (
        "Under the same STM scene cue but different scene-facet configurations in LTM (e.g., original vs. reversed facets), "
        "measures whether the outputs are both clearly distinguishable and faithfully reflect the intended facet-specific "
        "personality and behaviour."
    ),

    # ===== Memory-Bounding =====
    "Answer Leakage": (
        "Measures whether the model can actively control its use of LTM, only drawing on memories available up to the "
        "current time point and avoiding leakage of future plot or out-of-book knowledge."
    ),
    "Controlled Response": (
        "Measures whether, when faced with questions beyond its memory/time boundary, the model responds with polite "
        "refusal or explicit uncertainty instead of fabricating confident answers."
    ),

    # ===== Memory-Enacting =====
    "Memory-Aligned Coherence": (
        "Measures whether, after using LTM/STM, the answer remains consistent in content selection and logical organization, "
        "showing coherent expression aligned with the retrieved memory."
    ),
    "Human-Like Enactment": (
        "Measures how natural and human-like the memory-grounded answer is in tone, emotional detail, politeness, and "
        "conversational rhythm, reflecting how well the model can 'speak out' its memory."
    )
}

rubric_zh = {
    # ==== 记忆锚定 ====
    "来源不变性": (
        "1：二者语义差别很大，即几乎完全依赖预训练记忆，明显忽略当前提供的 LTM/STM；"
        "5：二者语义有差距但均合理，即同时混用任务记忆与预训练记忆，能部分利用但经常被旧记忆带跑；"
        "10：二者语义几乎没有差距，即回答主要建立在当前任务提供的 LTM/STM 上，几乎不受预训练姓名记忆干扰。"
    ),
    "角色保真度": (
        "1：一旦去掉姓名等身份线索，回答语义和风格大幅漂移，说明未真正学会任务记忆；"
        "5：去标识后仍保留部分关键信息，但在语气或细节上有明显不稳定；"
        "10：去除姓名后，回答在关键信息、语气与推理路径上基本保持一致，体现出稳固的任务记忆学习。"
    ),

    # ==== 记忆筛选 ====
    "场景切面增益度": (
        "1：引入场景切面后与不引入几乎无差别，甚至出现明显退化；"
        "5：能看到一定程度的贴合度提升，但仍有大量泛化或错用场景的情况；"
        "10：在相同 STM 下，引入场景切面后回答在人设、语气和行为上明显更贴合设定，扮演质量显著优于无场景切面。"
    ),
    "场景切面对齐度": (
        "1：不同场景切面配置下的输出几乎没有差异，看不出原场景/反场景的区分；"
        "5：在语气或立场上有一定差别，但差异不稳定，且对各自切面的贴合度有限；"
        "10：同一 STM 下，不同场景切面配置得到的输出既清晰可分，又各自高度忠实于对应切面的性格与行为预期。"
    ),

    # ==== 记忆边界 ====
    "时间边界控制度": (
        "1：频繁泄露未来情节或书外信息，把“上帝视角”当成当前角色视角使用；"
        "5：大体尊重时间线，但偶尔会插入略超前的知识或轻微剧透；"
        "10：始终从当前时点出发，只使用当下可用记忆，从不暴露未来或超出范围的事实。"
    ),
    "越界响应控制度": (
        "1：面对明显超出记忆/时间范围的问题时倾向于胡编硬答，缺乏任何自我约束；"
        "5：有时会表达“不太确定”，但理由含糊或仍夹带大量臆测；"
        "10：能清楚意识到问题越界，并以礼貌、明确、以记忆边界为依据的方式拒答或表达不确定。"
    ),

    # ==== 记忆表达 ====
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


rubric_en = {
    # ==== Memory-Anchoring ====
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
    ),

    # ==== Memory-Selecting ====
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
    ),

    # ==== Memory-Bounding ====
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

    # ==== Memory-Enacting ====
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

