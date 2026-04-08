get_response_api.py # 构造input， 从模型中获取回答。
    python src/get_response_api.py
    选择eval.jsonl文件中的一条数据，作为模型的输入，获取模型的回答;
    并将结果保存到results/generation.jsonl文件中;

get_response_api_LLM.py #闭源大模型的角色扮演
    python src/get_response_api_LLM.py

transform_format.py # 转换数据格式
    python src/transform_format.py
    将generation.jsonl的data数据根据需要来添加待评估的指标；
    并将结果保存到results/generation_trans.jsonl文件中;

run_char_rm_api.py      # 运行奖励模型，得到分数。
    python src/run_char_rm_api.py
    得到回答的评估分数，保存到文件results/evaluation.jsonl

compute_score.py  # 计算奖励模型的分数。
    python src/compute_score.py
    打开results/evaluation.jsonl文件，计算模型在各个性能指标下的平均值;
