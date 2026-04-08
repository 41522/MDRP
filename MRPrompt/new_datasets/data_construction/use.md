1. get_constructed_profiles.py
    python data_construction/get_constructed_profiles.py --input data/character/Un_constructed/character_profiles_{language}.json --output data/character/character_profiles_{language}.json --language {language}
        Arguments
            --input: Path to the input JSON file containing the character profiles .
            --output: Path to the output JSON file for the character profiles with detailed information.
            --language: The language of the character profiles (default: en).
    从角色名字列表中利用GPT查询角色详细信息，并保存为 JSON 文件。

2. distribute_data.py
    python new_datasets/data_construction/distribute_data.py --model_generation {model_generation} --language {language}