import os
import json
import requests
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = './storage/chroma'
COLLECTION_NAME = 'cs_cases'

OLLAMA_URL = 'http://localhost:11434/api/generate'
OLLAMA_MODEL = 'mistral'

EMBED_MODEL = "BAAI/bge-m3"

def ollama_generate(prompt: str, temperature: float =0.2) -> str:
    payload = {
        'model': OLLAMA_MODEL,
        'prompt': prompt,
        'stream': False,
        'options':{
            'temperature': temperature,
        }
    }
    r= requests.post(OLLAMA_URL, json=payload, timeout = 120)
    r.raise_for_status()
    return r.json().get('response', '').strip()

def build_prompt(user_q: str, contexts:list) -> str:
    """
    법률자문처럼 단정하지 않게, 근거 중심으로.
    contexts: [{"text":..., "meta":...}, ...]
    """
    context_block = []
    for i, c in enumerate(contexts, 1):
        meta = c['meta']
        src = meta.get('source', 'unknown')
        p1 = meta.get('page_start', '?')
        p2 = meta.get('page_end', '?')
        context_block.append(f"[근거{i}] 출처 = {src} p.{p1}-{p2}\n{c['text']}")
    ctx = '\n\n'.join(context_block)
    system ="""너는 '중대재해처벌법 관련 판례/자료'를 근거로 정보 제공을 하는 RAG 챗봇이다.
- 법률 자문을 제공하지 말고, 단정적 결론(예: '무조건 위법', '반드시 처벌')을 피한다.
- 질문이 사실관계에 따라 달라지면, 필요한 추가 사실관계를 먼저 물어본다.
- 답변은 반드시 아래 제공된 [근거] 범위 내에서만 작성하고, 근거 번호를 함께 인용한다.
- 근거가 부족하면 "근거 부족"이라고 말하고, 어떤 자료가 추가로 필요한지 제안한다.
출력 형식:
1) 요약 답변 (3~7문장)
2) 체크포인트 (불릿 3~6개)
3) 인용 근거: [근거1], [근거2] ...
"""
    
    prompt = f"""{system}
[사용자 질문]
{user_q}

[검색된 근거]
{ctx}
    
[답변]
"""
    return prompt

@st.cache_resource
def load_collection():
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name = EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function = emb_fn,
        metadata={'hnsw:space': 'cosine'}
    )
    return col

def search_contexts(col, query:str, k:int= 5):
    res = col.query(
        query_texts=[query],
        n_results= k,
        include=["documents", "metadatas", "distances"]
    )
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    out=[]
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({"text":doc, "meta":meta, "distance":dist})
    return out

st.set_page_config(page_title="중대재해 판례 RAG 챗봇", layout="wide")

st.title("중대재해처벌법 판례 RAG 챗봇🧰")
st.caption("주의: 본 도구는 법률 자문이 아닌 정보 제공 목적이며, 답변은 검색된 문서 근거에 한정됩니다.")

col = load_collection()

with st.sidebar:
    st.header("설정")
    k=st.slider("검색 문서 수 (top-k)", 3,10,5)
    temp = st.slider("모델 temperature", 0.0, 1.0, 0.2, 0.05)
    st.markdown("---")
    st.write("인덱스 경로:", CHROMA_DIR)
    st.write("컬렉션:", COLLECTION_NAME)
    
if "chat" not in st.session_state:
    st.session_state.chat =[]

user_q = st.chat_input("질문을 입력하세요 (예: 경영책임자 의무 판단 기준은?)")

#기존 대화 렌더
for role, msg, extras in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(msg)
        if extras and role =="assistant":
            with st.expander("근거 보기"):
                for i, c in enumerate(extras["contexts"], 1):
                    meta= c["meta"]
                    st.markdown(f"**[근거{i}]** 출처 : `{meta.get('source','?')}` /p.{meta.get('page_start','?')}-{meta.get('page_end','?')} / distance={c['distance']:.4f}")
                    st.text(c['text'][:1200] + ("..." if len(c["text"]) > 1200 else ""))

if user_q:
    st.session_state.chat.append(("user", user_q, None))
    with st.chat_message("user"):
        st.markdown(user_q)
        
    contexts = search_contexts(col, user_q, k=k)
    prompt =build_prompt(user_q, contexts)
    answer = ""
    try:
        answer =ollama_generate(prompt, temperature=temp)
    except Exception as e:
        answer = f"모델 호출 오류 : {e}\n\n-Ollama가 실행 중인지 확인: `ollama serve`\n- 모델 존재 확인: `ollama list`"
        
    st.session_state.chat.append(("assistant", answer,{"contexts": contexts}))
    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("근거 보기"):
            for i, c in enumerate(contexts, 1):
                meta = c["meta"]
                st.markdown(f"**[근거{i}]** 출처: `{meta.get('source','?')}` / p.{meta.get('page_start','?')}-{meta.get('page_end','?')} / distance= {c['distance']:.4f}")
                st.text(c["text"][:1200] + ("..." if len(c["text"]) > 1200 else ""))