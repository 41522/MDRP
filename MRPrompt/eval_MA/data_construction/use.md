1. change_character2MA.py
    python data_construction/change_character2MA.py

2. change_eval2MA.py
    python data_construction/change_eval2MA.py

3. valid_ABA.py
    python data_construction/valid_ABA.py --input data/eval/eval_{language}_virtual.jsonl --language {language}
    验证生成的eval_{language}_virtual.json是不是符合A-B-A-B...的格式，如果不是则人工介入审查；

4. get_new_eval.py
    python eval_MA/data_construction/get_new_eval.py --language {language}
