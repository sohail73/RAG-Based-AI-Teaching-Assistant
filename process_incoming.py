import numpy as np
import pandas as pd
import os
import json
import joblib
import requests
from sklearn.metrics.pairwise import cosine_similarity


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
     r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2:latest",
        "prompt": prompt,
        "stream":False
    })
     response = r.json()
     print(response)
     return response


# print(my_dicts)
df = joblib.load('embeddings.joblib')


incomming_qury = input("Ask a Qustion : ")
qustion_embbeding = create_embedding([incomming_qury])[0]

# Find similarities of qustion_emmbeding with oter wmbbeding
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)

similarities = cosine_similarity(np.vstack(df['embedding']),[qustion_embbeding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)

new_df = df.loc[max_indx]
# print(new_df[["title","number","text"]])

prompt = f'''I am learning python course here are video subtitle chunks 
containing videio title,vedio number , start time , end time in secondes , the
text at that time:

{new_df[["title","number","start","end","text"]].to_json(orient="records")}
------------------------------------------------------

"{incomming_qury}
user asked this qusstion related to the vieio chunk, you have to answer in a human way and show timeing in minuts or seconds(dont mention the above formete , its just for you ) where and how much 
contant is tought in which videio , if user asks unrelated qustion, tell him that you can only
answer qustion related to the course
'''
with open("prompet.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index,item["title"],item["number"], item["text"], item["start"],item["end"])