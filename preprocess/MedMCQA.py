import os
import pandas as pd
from openai import OpenAI
from decimal import Decimal, ROUND_HALF_UP
import math

def softmax_normalize_dict(d):
    exps = {k: math.exp(v) for k, v in d.items()}
    total = sum(exps.values())
    return {k: round(v / total, 4) for k, v in exps.items()}


def get_keywords_weights(output):
  o = output[11:-1]
  kw_split = o.split('>, <')
  length = len(kw_split)
  return length, kw_split


def remove_unseen_keyword(kws):
    remove_idx = list()
    for i, kw in enumerate(kws):
        k = kw.split(' ')[0]
        if k not in categories:
            remove_idx.append(i)
    # print(f'remove_idx is {remove_idx}')

    remove_idx.reverse()
    for index in remove_idx:
        kws.pop(index)
    # print(f'kws after removing is {kws}')
    return kws

def get_final_response(responses, rkws):
    for kw in rkws:
        kw_s = kw.split(' ')
        k = kw_s[0]
        w = Decimal(kw_s[1])
        # print(f'key is {k} & weight is {w}')
        if k not in responses.keys():
            responses[k] = w
        else:
            # responses[k] += w
            responses[k] = Decimal(responses[k]) + w
    # # 最后保留两位小数
    # for k in responses:
    #     responses[k] = float(responses[k].quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
    # 最后统一保留两位小数（注意一定是 Decimal 上调用 quantize）
    for k in responses:
        val = Decimal(responses[k])  # 确保是 Decimal 类型
        responses[k] = float(val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
          

# 载入数据集
# Login using e.g. `huggingface-cli login` to access this dataset
splits = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet', 'validation': 'data/validation-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/openlifescienceai/medmcqa/" + splits["train"])
dataset = 'MedMCQA'

seed = 42
# target_sample_count = 600
initial_sample_size = 1200

# Step 1: 采样一批候选数据
df_candidates = df.sample(n=initial_sample_size, random_state=seed)

print(len(df_candidates))


question_list = df_candidates['question'].tolist()
opa_list = df_candidates['opa'].tolist()
opb_list = df_candidates['opb'].tolist()
opc_list = df_candidates['opc'].tolist()
opd_list = df_candidates['opd'].tolist()
correct_answer_list = df_candidates['cop'].tolist()
question_try = question_list[:]
print(f'数据集一共有{len(question_try)}条数据')

# API设置
client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    # api_key=os.getenv("DASHSCOPE_API_KEY"), 
    api_key="your API KEY",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 数据类型初始化
id_list = list()
final_question_list = list()
final_opa_list = list()
final_opb_list = list()
final_opc_list = list()
final_opd_list = list()
final_correct_answer_list = list()
keywords_weights_list = list()
num_keywords_list = list()

categories = ['Math', 'Physics', 'Chemistry', 'Law', 'Engineering', 
              'Economics', 'Health', 'Psychology', 'Business', 'Biology', 
              'Philosophy', 'Computer Science', 'History', 'Medicine', 'Other']


multi_skill_question_num = 0
for idx, query in enumerate(question_try):
    print(f'### 现在对第{idx+1}个数据进行分析 ###')
    # print(query)
    # One dominant subject and maybe multiple subdomains.
    user_content = f"""Question: {query}
        What are the core knowledge, subjects or skills needed to solve this problem? List 2-5 keywords separated in comma, with the weights (0~1.0). These weights represent the proportion of these skills are needed in the question. And the proportion of all keywords sum to 1. You can ONLY generate from candidate keywords: Math, Physics, Chemistry, Law, Engineering, Economics, Health, Psychology, Business, Biology, Philosophy, Computer Science, History, Medicine, Other. Give ONLY the keywords only in the candidate keywords with weights, no other words or explanation. 
        Please follow this format: Keywords: <Math 0.6>, <Physics 0.3>, <Chemistry 0.1>..."""

    context = [{'role':'user','content':user_content}]

    responses = dict()
    for i in range(3):
        print(f'=== 这是第{i+1}次回答 ===')
        completion = client.chat.completions.create(
            model="qwen-turbo", # 此处以qwen-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
            messages=context,
            temperature=0,
            n=1
            )
        # LLM提炼keywords
        output = completion.choices[0].message.content
        kw_len, kws = get_keywords_weights(output)
        print(f'=== LLM提炼的keyword是{kws} ===')

        # 移除回答中未见的分类
        rkws = remove_unseen_keyword(kws)
        print(f'=== 移除未见分类后的keyword是{rkws} ===')

        # 合并三次回答
        get_final_response(responses, rkws)
    print(f'=== 合并回答的结果是{responses} ===')

    if len(responses.keys()) > 1:
        print(f'### 该数据符合要求，添加到数据集 ###')
        normalized_responses = softmax_normalize_dict(responses)
        id_list.append(idx)
        final_question_list.append(query)
        final_opa_list.append(opa_list[idx])
        final_opb_list.append(opb_list[idx])
        final_opc_list.append(opc_list[idx])
        final_opd_list.append(opd_list[idx])
        final_correct_answer_list.append(correct_answer_list[idx])
        keywords_weights_list.append(normalized_responses)
        num_keywords_list.append(len(responses.keys()))

        multi_skill_question_num += 1
    else:
        print(f'### 该数据keyword数量少于2, 不要该数据 ###')
        continue

    if multi_skill_question_num == 600:
        break

print(f'一共筛选了{multi_skill_question_num}条数据')

data = {'id': id_list,
        'question': final_question_list,
        'opa': final_opa_list,
        'opb': final_opb_list,
        'opc': final_opc_list,
        'opd': final_opd_list,
        'answer': final_correct_answer_list,
        'keywords': keywords_weights_list,
        'keywords num': num_keywords_list}
fdf = pd.DataFrame(data)
fdf.to_csv(f'/content/drive/MyDrive/Symbolic-MOE/final_{dataset}_keywrods.csv', index=False)
print('保存成功!')