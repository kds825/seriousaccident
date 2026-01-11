import os #파일 경로 관리
import re #정규표현식을 이용한 텍스트 정제
import json # 데이터 저장 포맷 처리
from dataclasses import dataclass, asdict #데이터를 구조화하여 관리하기 위한 도구
from typing import List, Dict, Tuple #가독성 높이기 위해 데이터 타입 명시

import fitz #pdf에서 텍스트를 읽어오는 핵심역할
from tqdm import tqdm # 작업 진행률을 시각적인 상태바로 보여줌
import chromadb #백터 데이터베이스, 텍스트를 숫자로 변환한 값을 저장하고 유사한 내용을 검색할때 사용

from chromadb.utils import embedding_functions #임베딩 모델을 쉽게 사용할 수 있게 도와주는 기능

DATA_PDF_DIR = './pdfs' #원본 PDF 파일들이 들어있는 폴더 경로
DATA_TXT_DIR = './txt' #PDF에서 추출한 텍스트 파일을 임시 저장할 경로
CHROMA_DIR ='./storage/chroma' #ChromaDB 데이터베이스 파일을 물리적으로 저장될 경로
COLLECTION_NAME = 'cs_cases' #DB 내에서 해당 데이터들을 묶어서 관리할 테이블 이름

SECTION_HINTS = [
    "주문", "이유", "사실관계", "범죄사실", "쟁점", "판단", "법리", "결론",
    "양형", "적용법조", "판시사항", "판결요지"
] #방대한 판결문 텍스트를 통째로 저장하면 AI가 답변 찾기 어려움.
#따라서 위 키워드르를 기준으로 내용을 자르거나(chunking), 지금 읽고 있는 부분이
#범죄 사실인지 판결이유인지 구분하는 인덱스 라인 역할

@dataclass #클래스를 만드려면 __init__이라는 복잡한 함수를 써야하지만, 이 변수는 이거야..라고 일일이 지정
#@dataclass를 쓰면 이 클래스는 오직 데이터를 담는 용도야 라고 선언 
class Chunk:
    doc_id: str #문서 고유 번호
    source: str #파일 경로
    page_start: int #해당 내용이 PDF 몇 페이지에 있는가
    page_end: int #해당 내용이 PDF 내 몇 페이지에 있는가?
    chunk_id: str # 잘려진 텍스트 조각의 번호
    text: str #실제 텍스트 내용
    meta: Dict[str, str] #그외 부가 정보(판결날짜, 법원 이름 등) #메타데이터를 함께 저장
    
def normalize_text(s: str) ->str:  #전처리 공정, 글자 긁을 때 줄바꿈, 공백 제거함수 -> 이 함수의 결과물은 str형태로 나올 것이다.
    s = s.replace('\u00a0', ' ') #줄바꿈 없는 공백을 일반 공백으로 바꿈.
    s = re.sub(r'[ \t]+', " ",s)  #띄어쓰기나 탭이 여러 개 연속해서 있으면 한칸만 남기기
    s = re.sub(r'\n{3,}', '\n\n',s) #엔커티 #3번 이상 연속이면 2번만 남김 #\n이 3번 이상 연속으로 나오는 구간을 찾기
    return s.strip() #문장 맨 앞과 맨 뒤에 붙은 불필요한 공백 제거 

def extract_pdf_pages(pdf_path: str) -> List[Tuple[int, str]]: #pdf파일 열어서 페이지별로 글자를 읽어오는 핵심 함수
#List[Tuple[int, str]]=> 정수 page, str문자열 -> [(1,"A")]
    doc = fitz.open(pdf_path) #라이브러리 이용해서, 지정된 경로의 pdf파일 열기 
    pages =[] #빈 바구니 만들기. 코드는 데이터를 담기 위한 빈 리스트를 생성하는 것
    for i in range(len(doc)): #첫페이지부터 마지막 페이지까지 반복
        page = doc[i]
        raw_text = page.get_text('text')
        text = normalize_text(raw_text)
        if text: #추출된 페이지가 비어있지 않은지 확인 
            pages.append((i+1, text)) #page 0부터 세는걸 1페이지부터 시작해서 리스트에 차곡차곡 쌓음
    doc.close()
    return pages

def read_txt_file(txt_path: str) -> str: #이미 텍스트파일로 저장된 데이터를 읽어오기.
    with open(txt_path, 'r', encoding ='utf-8') as f: #with->자동으로 닫아주기. "r"읽기 모드, encoding : 한글이 깨지지 ㅇ낳게
        return normalize_text(f.read()) #f.read() 파일안 모든글자 읽어오기
    #읽어온 글자를 다시 정규화,  

def guess_sections(text: str) -> List[Tuple[str, int]]:
    """ 
    섹션 헤더 위치를 대략적으로 찾기
    너무 강하게 정규식 걸면 오히려 깨져서, 가볍게 라인 단위로 탐색
    """  #docstring으로 파이썬에서 하면 이 설명이 그대로 나옴 
    lines = text.splitlines() #전체 텍스트를 엔터 기준으로 한줄 씩 나눔. 
    positions=[]  #섹션헤더 후보를 모아둘 리스트-> [("주문",0), ("이유", 1250)...]
    offset = 0 #지금 이 줄이 전체 텍스트에서 몇 번째 글자인지를 추적하는 변수, 나중에 이유가 어디서 시작된느지, 판단이 어디서부터인지 알아야 그 기준으로 텍스트를 쪼갬
    #이렇게 하는 이유, splitlines로 하면, ("주문","피고인을 처벌한다","이유"...)<<이렇게 되는데, offset은 이 1줄이 몇 번째인지 기록하기 위함임
    for line in lines: #판례 전체 텍스트를 한 줄씩 본다. 
        stripped = line.strip() #앞뒤 공백, 탭, 줄바꿈 제거 ex) " 주 문 "->"주 문"
        if 1<= len(stripped) <=12: #휴리스틱, 보통 '주문', '사실관계' 같은 제목은 짧아서, 한줄이 12글자가 넘는다면 제목이 아니라 일반 문장일 확률이 높음
            for h in SECTION_HINTS: #주문, 이유 등으로 시작하는지
                if stripped ==h or stripped.startswith(h): #이 줄이 h랑 완전히 같거나 h로 시작하면
                    positions.append((stripped, offset)) #positions에 append, [("주문",0), ("이유", 1320)]
                    break
        offset += len(line) +1 #지금까지 읽은 글자 수를 누적해서, 다음 줄의 시작 위치를 기록하는 코드 
    
    cleaned = [] #새로운 빈 바구니 
    seen = set()
    last_pos = -10**9 #아래 pos-last_pos=가 엄청 큰 양수가 뜸, 그래서 아래 if 절 처음엔 무조건 200이상 뜨게 만드는 기술임
    for title, pos in positions:
        if title in seen:
            continue
        if pos - last_pos >200: #휴리스틱, 같은 제목으로 리스트가 만들어지면,(ex : position =[("주문",0),("주문",15),....]) 이 제목이 바로 직전에 애택한 제목보다 200글자 이상 떨어져있으면 진짜 제목으로 인정하자
            cleaned.append((title,pos))
            seen.add(title) 
            last_pos = pos
    return cleaned

def chunk_text_by_sections(text: str, target_chars:int=1100, overlap_chars: int=100)->List[str]: #target_chars 한조각 최대 길이 / overlap_chars : 다음 chunk와 겹치게 가져갈 문자 수, 
    """
    1) 섹션 기준으로 큰 덩어리
    2) 그 안을 target_chars 기준으로 잘라 overlap 적용
    """
    sections = guess_sections(text) #주문, 이유, 판단 같은 제목 위치를 찾음
    if not sections: #섹션을 하나도 못찾았으면, 전체 문서를 그냥 하나의 큰 블록으로 처리
        big_blocks = [text] #최악의 경우라도 작동하게 함
    else:
        big_blocks =[] #섹션별 블록 담을 리스트 준비 
        for idx, (_, start) in enumerate(sections): #idx 섹션번호 _: 센션이름, start 해당 섹션의 텍스트 위치 
            end = sections[idx +1][1] if idx +1<len(sections) else len(text) #다음 섹션이 있으면 거기까지가 끝이고, 없으면 문서 끝까지가 끝이다.
            block = text[start:end].strip() #start ~end 사이 텍스트 잘라냄,  앞뒤 공백제거
            if block: #내용이 있을때만 추가함 
                big_blocks.append(block)
    chunks = [] #최종적으로 반환할 chunks들
    for block in big_blocks: #섹션 단위 블록 하나씩 처리
        if len(block) <= target_chars: #길이가 1100자 이하면, 그대로 chunk하나로 사용
            chunks.append(block) 
            continue
        start = 0  #블록 안에서 잘라갈 시작 위치 
        while start < len(block): #블록 전체를 다 덮을때까지 반복 
            end = min(len(block), start + target_chars) #1100자만큼 자르되, 블록길이는 넘지 않도록 안전처리
            piece = block[start:end].strip() #현재 구간 텍스트 추출, 앞뒤 공백 제거
            if piece: #내용 있을때만 추가 
                chunks.append(piece)
            if end>=len(block):
                break #더 자를게 없음 break
            start = max(0, end- overlap_chars) #다음 chunk는 이전 chunk 끝에서 overlap_chars 100 만큼 뒤로 물러나서 시작(문장 중간 끊김 방지)
    return chunks
    
def build_chunks_from_pdf(pdf_path: str) ->List[Chunk]: #pdf파일경로를 잘라내기 
    pages = extract_pdf_pages(pdf_path) #페이지번호, 해당 페이지 텍스 
    if not pages: #텍스트 추출 실패. 빈 pdf 쓸모없는 chunk 생성 방지 
        return []
    
    filename = os.path.basename(pdf_path) #파일 이름 정리, /data/docs/judgement.pdf => "judgement.pdf"
    doc_id=os.path.splitext(filename)[0] #확장자 제거 judgement.pdf -> judgement
    
    chunks: List[Chunk] =[] #결과물 저장소 
    
    full_text = "\n\n".join([t for _, t in pages]) #pages에서 페이지 번호 _ 는 버리고, 텍스트 t만 뽑아서 페이지 사이를 빈줄 두개로 연결
    full_text = normalize_text(full_text) #텍스트 정규화(텍스트를 연결하여 긴 문자열로 만든것)
    texts = chunk_text_by_sections(full_text) #긴 텍스트를 의미 단위로 잘게 쪼개는 커터
    
    for i, t in enumerate(texts):  #i는 chunk 번호, t는 chunk text
        chunk_id = f'{doc_id}::c{i:04d}' #doc_id는 판례파일의 이름, {i:04d} =>d는 정수, 4 전체자리수 4자리, 0 남는자리는 0으로 채움->판례A::c0003 등으로 정리함 
        meta = {
            'doc_id' : doc_id,
            'source' : filename,
            'type': 'pdf'
        } #검색 결과에서 어떤 문서에서 왔는지, 어떤 타입인지 알 수 있음 
        chunks.append(Chunk(
            doc_id = doc_id, #문서 식별
            source = filename, #파일 이름
            page_start=1, #pdf 처음부터 사용했다는 의미
            page_end=pages[-1][0], #마지막페이지 번호
            chunk_id=chunk_id, #고유 chunk id
            text =t, #실제 내용
            meta=meta #검색/필터용 정보
        ))
    return chunks

def build_chunks_from_txt(txt_path: str) ->List[Chunk]:
    filename = os.path.basename(txt_path) #파일 이름.확장자 추출
    doc_id = os.path.splitext(filename)[0]  #파일이름만 추출
    text = read_txt_file(txt_path) #텍스트파일 읽어서 하나의 문자열로
    if not text: 
        return [] #없으면 종료
    
    texts = chunk_text_by_sections(text) #텍스트를 섹션별로
    chunks: List[Chunk] = []  #결과 리스트 준비 
    for i, t in enumerate(texts): 
        chunk_id = f'{doc_id}::c{i:04d}'
        meta = {
            'doc_id':doc_id,
            'source':filename,
            'type':'txt'
        }
        chunks.append(Chunk(
            doc_id=doc_id,
            source=filename,
            page_start=1,
            page_end=1, #텍스트는 페이지라는 개념이 없어서 1페이지짜리 문서처럼 취급
            chunk_id=chunk_id,
            text=t,
            meta=meta
        ))
    return chunks

def main(): #main() 폴더에 있는 pdf와 txt를 싹 읽어서 chunks로 쪼갠뒤, ChromaDB에 임베딩해서 저장하는 파이프라인
    os.makedirs(CHROMA_DIR, exist_ok=True) #ChromaDB가 디스크에 데이터 저장할 폴더
    os.makedirs('./storage', exist_ok=True) #결과 기록 저장할 폴더, exist_ok=True는 이미 폴더 있어도 에러 내지말고 넘어가라는 뜻
    
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name = "BAAI/bge-m3"
    ) #문서가 텍스트 넣을때 임베딩 벡터로 변환, 그 변환기를 SentenceTransformer 기반으로 만들고, 모델은 BAAI/bge-m3사용
    client = chromadb.PersistentClient(path=CHROMA_DIR) #메모리 DB가 아니라 디스크에 저장되는 Chroma(껐다 켜도 인덱스가 남음)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, #COLLECTION_NAME라는 이름의 컬렉션을 있으면 가져오고, 없으면 새로 만듦
        embedding_function=emb_fn, #이 컬렉션에 문서를 넣으면 임베딩은 emb-fn 방식으로 숫자벡터로 변환해라
        metadata={'hnsw:space': 'cosine'} #벡터 유사도 기준으로 cosine을 쓰겠다는 의미 / 벡터를 빠르게 찾기 위한 내부 구조자료임 
    )
    all_chunks: List[Chunk] = [] #PDF/TXT에서 나온 chunk를 전부 여기에 누적
    
    pdf_files = [os.path.join(DATA_PDF_DIR, f) for f in os.listdir(DATA_PDF_DIR) if f.lower().endswith(".pdf")]
    txt_files = [os.path.join(DATA_TXT_DIR, f) for f in os.listdir(DATA_TXT_DIR) if f.lower().endswith(".txt")]
    #DATA_PDF/TXT_DIR 폴더 안 파일들 중 .pdf만 골라서 전체 경로로 만들기 
    #.lower()는 대문자 확장자(.PDF)도 잡기 위함 
    for p in tqdm(pdf_files, desc='PDF ingest'): #tqdm 진행바 표시, 
        all_chunks.extend(build_chunks_from_pdf(p)) #pdf를 하나씩 꺼내서 모든 조각들을 all_chunks에 계속 쏟는다
    for t in tqdm(txt_files, desc = "TXT ingest"):
        all_chunks.extend(build_chunks_from_txt(t))
        
    if not all_chunks:
        print("No documents found. Put PDFs into ./pdfs or TXT into ./txt")
        return #인덱싱할게 없으면 안내 메시지 출력하고 main() 종료
    
    ids = [c.chunk_id for c in all_chunks] #각 chunk의 고유 ID 리스트
    docs = [c.text for c in all_chunks] #각 chunk의 텍스트 리스트
    metas=[] #메타데이터 리스트 만들 준비 
    for c in all_chunks: 
        m=dict(c.meta) #(c.meta)를 그대로 쓰지 않고 dict로 복사본 만듦(원본을 직접 수정하지 않으려고)
        m['page_start']=c.page_start #복사본 m에 page_start와 end 추가
        m['page_end']=c.page_end
        metas.append(m) #그걸 metas에 저장 
        
    batch = 256 #적당히 배치로 나눠서 upsert 
    for i in tqdm(range(0, len(ids), batch), desc = 'Indexing to Chroma'): #0~끝까지 256씩 점프, desc는 설명용 라벨
        j=min(len(ids), i+batch) #i는 배치 시작 인덱스, j는 마지막 배치를 안전하게 처리하기 위함. 256배수가 아닌 마지막 배치수
        collection.upsert(   #upsert = update+insert : id가 없으면 새로 넣고, id가 있으면 덮어쓴다
            ids = ids[i:j], #i부터 j-1번째까지 chunk id 들
            documents = docs[i:j], #chunk text
            metadatas = metas[i:j], #부가 정보 
        )
    with open('./storage/index_manifest.jsonl', 'w', encoding='utf-8') as f: #json lines 포맷, 한줄에 json하나씩=> ./storage 파일경로, "w" 새로쓰기(기존파일 있음 덮어쓰기), encoding 한글깨짐 방지, with는 작업 끝나면 자동으로 파일 종료
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + '\n') #asdict(c):chunk가 dataclass라면 객체를 dict로 반환, ensure_ascii 한글이 꺠지지 않고 그대로 저장
            #json.dumps : 파이썬 dict -> json문자열
    print(f'Done, Indexed chunks: {len(all_chunks)}') #총 몇개 chunk 들어갔는지
    print(f'Chroma dir: {CHROMA_DIR}, collection: {COLLECTION_NAME}') #저장위치, 컬렉션 이름이 뭔지 출력 

if __name__ == "__main__":
    main()