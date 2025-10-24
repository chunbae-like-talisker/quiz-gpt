# 🍔 Chunbae’s QuizGPT

> 문서 또는 위키피디아 기반으로 자동 퀴즈를 생성해주는 Streamlit + LangChain + OpenAI 기반의 퀴즈 생성 앱  
> 파일 업로드 또는 검색어 입력 → 문서 임베딩 → LLM 기반 퀴즈 생성 → 실시간 풀이까지 가능한 미니 RAG 프로젝트

---

## 🚀 주요 기능

- **문서 업로드 / 위키 검색 지원**: PDF, TXT, DOCX 파일 업로드 또는 위키 검색어 입력 가능
- **RAG 기반 퀴즈 생성**: GPT가 문서 내용을 바탕으로 객관식 퀴즈 7개 자동 생성
- **난이도 선택 지원**: "Hardcore" 모드 토글로 문제 난이도 설정 가능
- **4지선다형 객관식**: 각 문제는 1개의 정답 + 3개의 오답으로 구성됨
- **힌트 제공**: 틀릴 경우, 정답을 유도하는 간접적 힌트 제공
- **Perfect 점수 이벤트**: 모든 문제 정답 시 특별 이벤트 발생 (`st.balloons()` 등)
- **실시간 스트리밍 응답**: OpenAI 응답을 Streamlit UI에서 실시간 표시
- **로컬 캐시 저장**: 동일 문서 재업로드 시 빠른 임베딩 결과 불러오기

---

## 🧠 사용 기술 스택

| 분야              | 기술                                                                     |
| ----------------- | ------------------------------------------------------------------------ |
| **Frontend/UI**   | [Streamlit](https://streamlit.io/)                                       |
| **LLM Interface** | [LangChain](https://python.langchain.com/)                               |
| **Vector DB**     | [FAISS](https://github.com/facebookresearch/faiss)                       |
| **Model**         | `gpt-5-nano-2025-08-07` (via [OpenAI API](https://platform.openai.com/)) |
| **Memory**        | `ConversationSummaryBufferMemory`                                        |

---

## ⚙️ 실행 방법

```bash
# 🧩 개발 환경
Python 3.11.14

# 1️⃣ 가상환경 생성 및 활성화
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# 또는
.venv\Scripts\activate      # Windows

# 2️⃣ 패키지 설치
pip install -r requirements.txt

# 3️⃣ 실행
streamlit run app.py
```
