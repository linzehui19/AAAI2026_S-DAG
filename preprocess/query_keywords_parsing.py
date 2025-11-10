import os
import pandas as pd
from openai import OpenAI


def get_keywords(output):
  o = output[11:-1]
  kw_split = o.split('>, <')
  length = len(kw_split)
  return length, kw_split

dataset = 'MedMCQA_train'
df = pd.read_json(f"/content/drive/MyDrive/Symbolic-MOE/{dataset}.json")
# print(df.head())
question_list = df['question'].tolist()
question_try = question_list[:]
print(len(question_try))
# print(question_try)

client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    # api_key=os.getenv("DASHSCOPE_API_KEY"), 
    api_key="your_api_key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

keywords_list = list()
len_keywords_list = list()

multi_skill_question_num = 0
for idx, query in enumerate(question_try):
    print(f'It is {idx+1}th round now')
    # print(query)
    # One dominant subject and maybe multiple subdomains.
    user_content = f"""Question: {query}
        What are the core knowledge, subjects or skills needed to solve this problem? List 2-5 keywords separated in comma, with the weights (0~1.0). These weights represent the proportion of these skills are needed in the question. And the proportion of all keywords sum to 1. You can ONLY generate from candidate keywords: Math, Physics, Chemistry, Law, Engineering, Economics, Health, Psychology, Business, Biology, Philosophy, Computer Science, History, Medicine, Other. Give ONLY the keywords only in the candidate keywords with weights, no other words or explanation. 
        Please follow this format: Keywords: <Math 0.6>, <Physics 0.3>, <Chemistry 0.1>..."""

    context = [{'role':'user','content':user_content}]


    completion = client.chat.completions.create(
        model="qwen-turbo", # 此处以qwen-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        messages=context,
        temperature=0,
        n=1
        )
    
    output = completion.choices[0].message.content

    kw_len, kws = get_keywords(output)

    keywords_list.append(kws)
    len_keywords_list.append(kw_len)

    if kw_len > 1:
        multi_skill_question_num += 1

print(f'There are {multi_skill_question_num} multi-skill question in dataset(total {len(question_try)}) and the ratio is {multi_skill_question_num/len(question_try)}')

data = {'question': question_try,
        'keywords': keywords_list,
        'keywords num': len_keywords_list}
fdf = pd.DataFrame(data)
fdf.to_csv(f'/content/drive/MyDrive/Symbolic-MOE/{dataset}_keywrods.csv', index=False)
print('Save successfully!')