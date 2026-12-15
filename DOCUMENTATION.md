# 📘 DotPy Study Buddy: Documentation

<div dir="rtl">

الملف ده بيشرح **كل ملف في المشروع**: بيعمل إيه، وإيه أهم حاجة فيه، وأهم الـ functions، ودوره في المشروع ككل. وبيشرح كمان **ليه استخدمنا Docker**، و**إيه اللي اتغير قبل وبعد Docker**. التفاصيل الكاملة والـ lessons learned موجودة في `README.md`.

## 1. الصورة الكبيرة في سطور

**DotPy Study Buddy** مساعد مذاكرة لكورس DotPy LLM. الطالب بيسأل **بالكتابة أو بالصوت** (عربي أو إنجليزي)، والـ agent بيدوّر في مادة الكورس أو في الملفات اللي الطالب رفعها، ويرد **ومعاه المصدر**. كمان بيقدر يحفظ notes ويعمل flashcards ويمتحن الطالب.

كل الـ AI APIs من **Groq** (مجاني): الـ LLM (`gpt-oss-20b`)، والـ ASR (Whisper)، والـ TTS (Orpheus). الـ embeddings بس بتتعمل local على الـ CPU، لأن Groq معندوش embeddings API.

المشروع متقسّم لـ **4 services**، كل service في **فولدر لوحده** وليها **Dockerfile** و **image** لوحدها:

| الـ Service | الفولدر | الدور | Port |
|---|---|---|---|
| **Frontend** | `frontend/` | واجهة Streamlit بس، مفيهاش أي AI ولا API key | 8501 |
| **Backend** | `backend/` | الـ brain: الـ LangGraph agent والصوت، وهو الوحيد اللي معاه الـ Groq key | 8000 |
| **RAG** | `rag/` | الـ knowledge: Chroma والـ embeddings ومادة الكورس | 8001 |
| **MCP** | `mcp_server/` | أدوات المذاكرة: notes و flashcards | 8002 |

**رحلة السؤال:** الطالب ← `frontend` ← `backend` (لو صوت: Whisper) ← الـ agent بيختار tool: `rag` (الكورس أو ملفاتك) / web search / `mcp` (notes و flashcards) ← الإجابة بترجع **stream** للـ `frontend` ← (لو صوت: Orpheus).

**المشروع بيطبّق كل حاجة اتشرحت في الكورس:**

| الفكرة | فين في المشروع |
|---|---|
| Embeddings و Hugging Face models (سيشن 1–3) | `rag/rag.py`: موديلين embeddings شغالين local |
| System prompt و memory و LLM-as-judge (سيشن 4) | `backend/agent.py` و `backend/evaluate.py` |
| RAG و Chroma و citations (سيشن 5) | `rag/` كله |
| ReAct loop و LangGraph (سيشن 6) | `backend/agent.py` |
| ASR و TTS (سيشن 7) | `backend/voice.py` |
| MCP server (سيشن 8) | `mcp_server/server.py` |
| UI كاملة (سيشن 9) | `frontend/app.py` |
| Docker و microservices | `Dockerfile` في كل فولدر + `docker-compose.yml` |

## 2. هيكل المشروع (Project Structure)

كل ملف وفولدر في المشروع، ومعاه سطر بيقول بيتكلم عن إيه. الشرح التفصيلي في الأقسام اللي بعد كده.

</div>

```
DotPy_Study_Buddy/
│
├── frontend/                  # SERVICE 1: the UI (Streamlit)                  -> its own image
│   ├── app.py                 # chat page: text + voice modes, file upload, streamed answers
│   ├── .streamlit/config.toml # headless mode + DotPy theme color
│   ├── requirements.txt       # streamlit, httpx
│   ├── Dockerfile             # how to build the frontend image
│   └── .dockerignore          # what stays out of the image
│
├── backend/                   # SERVICE 2: the brain (FastAPI)                 -> its own image
│   ├── main.py                # the API: /chat (streaming), /transcribe, /speak, /files
│   ├── agent.py               # LangGraph agent: system prompt, tools, loop cap, memory
│   ├── voice.py               # Groq Whisper (ASR) + Groq Orpheus (TTS)
│   ├── config.py              # models, the other services' URLs, agent limits
│   ├── evaluate.py            # golden-set evaluation, LLM-as-judge (+ LangSmith)
│   ├── tests/                 # test_agent.py + test_voice.py (8 tests)
│   └── requirements.txt · Dockerfile · .dockerignore
│
├── rag/                       # SERVICE 3: the knowledge (FastAPI + Chroma)    -> its own image
│   ├── main.py                # the API: /search, /files
│   ├── rag.py                 # load -> chunk -> embed -> Chroma -> search with citations
│   ├── course/                # the course material the bot answers from (27 files)
│   ├── tests/                 # test_rag.py (5 tests)
│   └── requirements.txt · Dockerfile · .dockerignore
│
├── mcp_server/                # SERVICE 4: the study tools (MCP)               -> its own image
│   ├── server.py              # FastMCP: notes + flashcards (tools, resource, prompt)
│   ├── tests/                 # test_server.py (2 tests)
│   └── requirements.txt · Dockerfile · .dockerignore
│
├── docker-compose.yml         # runs the 4 images together: networks, volumes, start order
├── .env.example               # template for the API keys (copy it to .env)
├── .env                       # YOUR keys (secret: only the backend receives it)
├── .gitignore                 # what Git ignores (.venv, .env, caches)
├── README.md                  # the full guide (Arabic): idea, architecture, run, lessons learned
├── DOCUMENTATION.md / .pdf    # this document
├── slides/                    # the graduation presentation (.pptx)
└── assets/                    # screenshots used in the README
```

<div dir="rtl">

**إزاي تقرا الهيكل ده:** كل فولدر من الـ 4 هو **service كاملة لوحدها**: الكود بتاعها، والـ `requirements.txt` بتاعها (الباكدجات اللي **هي بس** محتاجاها)، والـ `Dockerfile` اللي بيحوّلها لـ image، والـ `.dockerignore` اللي بيحدد إيه مايدخلش الـ image، والـ tests بتاعتها. والـ `docker-compose.yml` في الـ root هو اللي بيشغّل الـ 4 مع بعض.

---

## 3. الـ Services: الكود ملف ملف

### 3.1 `frontend/app.py`: الواجهة (Streamlit)

**مهمته:** الصفحة اللي الطالب بيستخدمها. **مفيهوش أي AI**: كل حاجة بيطلبها من الـ backend بـ HTTP (`BACKEND_URL`).

**أهم اللي فيه:**
- **`api(method, path)`:** function واحدة لكل طلبات الـ backend. لو الـ backend رجّع error (زي rate limit)، بتحوّله لـ exception برسالة واضحة تظهر في الصفحة.
- **`chat_events(question)`:** بتبعت السؤال لـ `/chat` وبتقرا الإجابة **سطر سطر وهي بتتولد** (streaming). كل سطر event: `tool` (اسم الأداة اللي اشتغلت) أو `text` (حتة من الإجابة).
- **الـ Sidebar:** اختيار الـ mode (💬 Text أو 🎙️ Voice)، و **📚 My files**: رفع PDF/DOCX/PPTX/TXT/MD (كل ملف بيترفع مرة واحدة بس)، وعرض الملفات وجنب كل واحد زرار حذف، وأمثلة أسئلة، وزرار 🧹 New chat.
- **الـ Input:** `st.chat_input` للكتابة، و `st.audio_input` للصوت ثم `/transcribe`. كل تسجيل بيتجاوب مرة واحدة بس.
- **الإجابة:** `st.write_stream` بيعرضها token بـ token، والـ tools بتظهر فوقها (`🔧 search_course → quiz_me`). في الـ voice mode بينده `/speak` والصوت بيشتغل لوحده.
- **الـ Memory:** `thread_id` لكل browser tab، والـ backend بيفتكر المحادثة بيه.

### 3.2 `backend/`: الـ Brain

**`main.py`: الـ API (FastAPI).** الـ service الوحيدة اللي معاها الـ Groq key، والـ frontend مابيكلمش غيرها.

| Endpoint | بيعمل إيه |
|---|---|
| `POST /chat` | بيشغّل الـ agent ويرجّع الإجابة **stream** (سطر JSON لكل event). لو حصل error في النص بيبعته كآخر event |
| `POST /transcribe` | صوت ← نص (Whisper) |
| `POST /speak` | نص ← WAV (Orpheus) |
| `GET / POST / DELETE /files` | بيوصّل طلبات الملفات للـ `rag`، لأن الـ frontend مش شايف الـ `rag` أصلًا |
| `GET /health` | للـ Docker healthcheck |

- **`lifespan`:** أول ما الـ service تقوم، بتوصل بالـ MCP server وتبني الـ agent مرة واحدة.
- **`show_error`:** أي error بيرجع كرسالة مقروءة (`{"detail": ...}`) بدل "Internal Server Error".

**`agent.py`: الـ LangGraph Agent.** graph متعمل بإيدينا: `START → agent → (tools → agent)* → END`.
- **`SYSTEM_PROMPT`:** شخصية "DotPy Buddy"، وقواعد: ابدأ بـ `search_course`، واكتب citation لكل معلومة، ورد بلغة الطالب (العربي بالمصري)، وخلي الإجابة أقل من 120 كلمة. وفيه **refusal rules**: مفيش حل tasks متقيّمة، ولا نصايح طبية أو قانونية أو مالية.
- **الـ Tools:** `search_course` و `search_my_files` (بينادوا الـ `rag` بـ `rag_search()`)، و `web_search` (DuckDuckGo)، وأدوات الـ MCP من `load_mcp_tools()` (streamable HTTP).
- **Helpers:**
  - `build_context()`: آخر 2 turns بيروحوا كاملين للـ LLM، والأقدم سؤال وإجابة بس، عشان نوفر tokens.
  - `tool_rounds()`: بيعد كام مرة الـ agent نادى tools من آخر سؤال.
  - `flatten()`: عند الـ loop cap بيحوّل الـ tool calls لنص عادي، فالموديل يُجبَر يجاوب (Groq بيرفض بـ `tool_use_failed` غير كده).
  - `as_text()`: بيطلّع النص من الـ content blocks اللي بترجعها أدوات الـ MCP.
- **`build_agent(tools, llm=None)`:**
  - `agent_node`: بينده الـ LLM بالـ tools، ولو وصل `MAX_TOOL_ROUNDS` بينده من غير tools.
  - `tool_node`: بينفّذ الـ tools، و**أي error بيرجع كنص** بدل ما يوقّع الشات.
  - `route`: لو فيه tool calls يروح لـ `tools`، غير كده `END`.
  - الـ memory: `InMemorySaver` لكل `thread_id`. والـ `llm` ممكن ييجي من بره، عشان الـ tests تستخدم fake LLM.
- **`astream_answer()`:** بيطلّع `("tool", name)` و `("text", token)` وهي بتتولد.

**`voice.py`: الصوت.**
- `transcribe`: Whisper بيعرف اللغة لوحده.
- `clean_for_speech`: بيشيل الـ citations والـ URLs والـ markdown.
- `speak`: بيختار الصوت العربي لو فيه حروف عربي، وبيقسم النص لأجزاء ≤ 200 حرف (حد Orpheus).
- `join_wavs`: بيلزق الأجزاء في WAV واحد، ويصفّر طول الـ header، لأن Orpheus بيبعته "مش معروف".

**`config.py`:** موديلات Groq (`LLM_MODEL` ممكن يتغير من `.env`)، والأصوات (`diana` و `noura`)، وعناوين الـ services التانية (`RAG_URL` و `MCP_URL`، و Docker بيحطهم بأسماء الـ containers)، و `MAX_TOOL_ROUNDS = 5` و `MAX_HISTORY = 8`.

**`evaluate.py`:** **golden set** من 6 أسئلة (منهم سؤال لازم يترفض). فيه evaluator اسمه `correct` (**LLM-as-judge**: PASS/FAIL)، وواحد اسمه `cited` (لازم يكون فيه اسم ملف من الكورس). لو فيه `LANGSMITH_API_KEY` النتيجة بتبقى experiment في LangSmith، ولو مفيش بيطبع جدول.

### 3.3 `rag/`: الـ Knowledge

**`rag.py`: الـ RAG pipeline** (Load ← Chunk ← Embed ← Store ← Search). database واحدة فيها **2 collections**: `course` (مادة الكورس، بيتعملها index لوحده أول مرة) و `my_files` (ملفات الطالب).

| Function | بتعمل إيه |
|---|---|
| `load_pdf` / `load_pptx` / `load_docx` / `load_text` | loaders بتاخد **(اسم الملف، الـ bytes)**: كل صفحة أو slide بتبقى `Document` ومعاها `source` و `page` |
| `load_pptx` + `slide_text` | **contextual chunks**: كل slide بيبدأ بعنوان الـ deck، والـ header المتكرر والـ slides الفاضية بيتشالوا |
| `load_chunks` | أي ملف ← chunks بحجم 800 حرف و overlap 100 |
| `LocalEmbeddings` | FastEmbed جوه interface الـ LangChain. الموديل بيتحمّل **أول ما يتستخدم بس**، والـ query بيتحط قبلها الـ instruction بتاعة الموديل، والـ embedding بيتعمل في batches صغيرة (16) عشان الـ memory |
| `EMBEDDINGS` + `embeddings()` | BGE الصغير للكورس الإنجليزي، و Qwen3 الـ multilingual لملفات الطالب (عربي كمان) |
| `get_store` / `index_course` | بيفتح الـ collection، وأول مرة بيعمل index للكورس (27 ملف ← 240 chunk) |
| `add_file` / `list_files` / `remove_file` | ملفات الطالب: إضافة (وبتستبدل لو الاسم موجود)، وعرض (مع عدد الـ chunks)، وحذف |
| `cite` / `search` | أهم function: أقرب 6 chunks، وكل واحد عليه label زي `[Session_05_Presentation.pptx p.11]` |

**`main.py`: الـ API (FastAPI).** `GET /search` (الـ `collection` لازم تبقى `course` أو `my_files`)، و `GET`/`POST`/`DELETE /files` (الملف البايظ بيرجع 400 برسالة واضحة)، و `/health`. الـ `lifespan` بيعمل index للكورس قبل ما الـ service تبدأ تستقبل طلبات.

**`course/`:** مادة الكورس (التفاصيل في قسم 7).

### 3.4 `mcp_server/server.py`: الـ MCP Server

server بـ **FastMCP** شغال **streamable HTTP** على `:8002/mcp`، وبيطبّق الـ 3 primitives بتوع MCP. الداتا في `study_data.json` (على volume).

| النوع | الاسم | بيعمل إيه |
|---|---|---|
| Tool | `save_note(title, body)` | بيحفظ note بالتاريخ |
| Tool | `search_notes(query)` | بيدوّر في الـ notes (كلها لو الـ query فاضي) |
| Tool | `add_flashcard(topic, question, answer)` | بيضيف flashcard تحت topic |
| Tool | `quiz_me(topic)` | flashcard عشوائي، ولو مفيش بيقول للـ agent يعمل flashcards الأول |
| Resource | `study://progress` | عدد الـ notes والـ flashcards لكل topic |
| Prompt | `exam_prep(topic)` | template جاهز للمراجعة |

`load()` و `save()` بيقروا ويكتبوا الـ JSON (بـ `ensure_ascii=False` عشان العربي يفضل مقروء).

---

## 4. Docker

### 4.1 يعني إيه Docker، وليه استخدمناه؟

**Docker** بيحط كل service جوه **container**: صندوق معزول فيه الكود ونسخة Python والباكدجات بالـ versions المظبوطة، وبيشتغل بنفس الشكل على أي جهاز. الـ **Dockerfile** هو "الوصفة" اللي بتحوّل فولدر لـ **image**، والـ **container** هو الـ image وهي شغالة. و **Docker Compose** بيشغّل كذا container مع بعض وبيوصّلهم على **Docker networks**.

**لازمة Docker في المشروع ده:**

| الفايدة | يعني إيه هنا |
|---|---|
| **بيشتغل عند أي حد** | اللي هيصحح المشروع مش محتاج Python ولا venv ولا يسطّب باكدجات. محتاج Docker بس وأمر واحد |
| **كل service لوحدها** | كل فولدر image لوحده: تقدر تعدّل أو تعمل restart أو rebuild لواحدة من غير الباقي، أو تبدّل واحدة (مثلًا Streamlit بـ React) من غير ما تلمس التانيين |
| **باكدجات أقل في كل image** | كل service فيها اللي محتاجاه بس: الـ `mcp` فيه باكدج `mcp` بس، والـ `frontend` مفيهوش أي مكتبة AI |
| **أمان** | الـ Groq key مع الـ `backend` بس، ومش جوه أي image. والـ `frontend` مايقدرش يوصل للـ `rag` ولا للـ `mcp` (network تانية). وفيه port واحد بس مفتوح، وعلى جهازك بس. والـ containers مش بتشتغل بـ root |
| **الداتا محفوظة** | الـ index والموديلات والـ notes في **volumes**: بتفضل موجودة بعد أي rebuild، و `down -v` بيمسحها |
| **ثبات** | **healthchecks** + **ترتيب تشغيل** (الـ backend مايبدأش قبل ما الـ `rag` يخلص الـ index) + **restart تلقائي** |
| **جاهز للـ Deployment** | نفس الـ `docker-compose.yml` يترفع على أي server من غير تعديل |

### 4.2 الفرق قبل Docker وبعد Docker

**قبل Docker:** كل الملفات في فولدر واحد، وكل حاجة شغالة في **process واحد**. الـ Streamlit نفسه كان بيشغّل الـ agent جواه، والـ MCP server بيشتغل **child process** بـ stdio، و Chroma مجرد **فولدر** جنب الكود.

</div>

```
BEFORE DOCKER: one machine, one Python process

  ┌──────────────────── your Windows PC (.venv, Python 3.12) ────────────────────┐
  │  python -m streamlit run app.py                                              │
  │  ┌────────────────────────────────────────────────────────────────────────┐  │
  │  │ app.py + agent.py + rag.py + voice.py   (one process)                  │  │
  │  │      │  stdio pipe                    │  reads / writes files          │  │
  │  │      ▼                                ▼                                │  │
  │  │  mcp_server.py (child process)   chroma_db/  uploads/  study_data.json │  │
  │  └────────────────────────────────────────────────────────────────────────┘  │
  └───────────────────────────── internet: Groq API ─────────────────────────────┘
```

<div dir="rtl">

**بعد Docker:** **4 services**، كل واحدة **فولدر + Dockerfile + image + container**، بيكلموا بعض بـ HTTP على **2 networks**، والداتا في **2 volumes**.

</div>

```
AFTER DOCKER: 4 images / containers, 2 networks, 2 volumes

             ┌─────────────────────── frontend-net ────────────────────────┐
 browser ────┼──► frontend :8501 ──── HTTP ────► backend :8000 ────────────┼───► internet
 127.0.0.1   │    Streamlit UI                     agent + voice           │     (Groq API,
             └──────────────────────────────────────┬──────────────────────┘      web search)
                                                    │ HTTP
             ┌──────────────────────── backend-net ─┼──────────────────────┐
             │                    ┌─────────────────┴───────────┐          │
             │                    ▼                             ▼          │
             │                rag :8001                     mcp :8002      │
             │                Chroma + embeddings           notes +        │
             │                + course/                     flashcards     │
             │                [rag-data]                    [mcp-data]     │
             └─────────────────────────────────────────────────────────────┘
   [volume] = data on a Docker volume.  backend is on both networks; frontend cannot reach rag or mcp.
```

<div dir="rtl">

**المقارنة بالتفصيل:**

| النقطة | قبل Docker | بعد Docker |
|---|---|---|
| **التسطيب** | Python 3.12 + venv + `pip install` (حوالي 666MB) على كل جهاز | Docker بس، والباكدجات جوه الـ images |
| **التشغيل** | 4 أوامر: venv، و pip، و `.env`، و streamlit | أمر واحد: `docker compose up -d --build` |
| **تنظيم الكود** | كل الملفات في فولدر واحد | فولدر لكل service: `frontend` و `backend` و `rag` و `mcp_server` |
| **الـ Images** | — | 4 images، كل واحد من الـ `Dockerfile` اللي في فولدره |
| **الـ UI** | Streamlit بيشغّل الـ agent جواه (event loop في background thread) | Streamlit واجهة بس، بيكلم الـ `backend` بـ HTTP |
| **Chroma** | فولدر `chroma_db/` بيفتحه الـ app | جوه service الـ `rag`، والوصول ليه عن طريق API |
| **الـ MCP server** | child process بيتكلم بـ **stdio** وبيموت مع الـ app | service مستقلة بـ **streamable HTTP** على `http://mcp:8002/mcp` |
| **الـ Dependencies** | `requirements.txt` واحد كبير لكل حاجة | كل service الـ `requirements.txt` بتاعها بس |
| **الداتا** | فايلات متفرقة جنب الكود | 2 volumes: `rag-data` و `mcp-data` |
| **الـ Network** | كل حاجة جوه process واحد | `frontend-net` و `backend-net`: الـ frontend مايشوفش الـ rag ولا الـ mcp |
| **الـ Secrets** | `.env` جنب الكود وكل الكود بيقراه | الـ `backend` بس بياخده، وقت التشغيل |
| **لو حاجة وقعت** | تقفل وتشغّل بإيدك | healthchecks + restart تلقائي |

### 4.3 الـ `Dockerfile` والـ `.dockerignore` في كل فولدر

الـ 4 Dockerfiles ماشيين على نفس الخطوات عشان يبقوا سهلين في الشرح:
`FROM python:3.12-slim` ← `COPY requirements.txt` + `pip install` (الأول، عشان الـ cache) ← `COPY . .` ← user عادي مش root ← `EXPOSE` ← `HEALTHCHECK` ← `CMD`.

| الفولدر | أهم حاجة في الـ Dockerfile | الـ `.dockerignore` بيمنع |
|---|---|---|
| `frontend/` | `CMD streamlit run app.py` على `0.0.0.0:8501`، وفحص `/_stcore/health` | الـ caches والـ Dockerfile نفسه |
| `backend/` | `CMD uvicorn main:app` على port 8000، وفحص `/health` | الـ caches و **`.env`** (الـ key مايدخلش الـ image أبدًا) |
| `rag/` | `CHROMA_DIR` و `FASTEMBED_CACHE_PATH` على `/data` (الـ volume)، و `start-period=300s` لأن أول تشغيل بينزّل الموديل ويعمل index | الـ caches و `chroma_db/` المحلي |
| `mcp_server/` | `STUDY_DATA=/data/study_data.json`، و `CMD python server.py` على port 8002 | الـ caches و `study_data.json` المحلي |

### 4.4 `docker-compose.yml`

- **`build: ./frontend`** وهكذا: كل service بتتبني من الفولدر بتاعها، والنتيجة 4 images: `dotpy-study-buddy-frontend` و `-backend` و `-rag` و `-mcp`.
- **ترتيب التشغيل (`depends_on`):** `rag` و `mcp` يبقوا healthy، وبعدين `backend`، وبعدين `frontend`.
- **Networks:** `frontend-net` فيها (`frontend` + `backend`)، و `backend-net` فيها (`backend` + `rag` + `mcp`). الـ `backend` هو الكوبري الوحيد بينهم.
- **Ports:** `127.0.0.1:8501` للـ `frontend` بس. الباقي مش مفتوح برّه Docker.
- **Secrets:** `env_file: .env` للـ `backend` بس.
- **Environment:** `BACKEND_URL=http://backend:8000` و `RAG_URL=http://rag:8001` و `MCP_URL=http://mcp:8002/mcp`. جوه الـ network، اسم الـ service هو اسم الـ host بتاعها.
- **Volumes:** `rag-data` (الـ database والموديلات) و `mcp-data` (الـ notes والـ flashcards).

**أهم الأوامر:**

</div>

```powershell
copy .env.example .env                            # once: put your GROQ_API_KEY in it
docker compose up -d --build                      # build the 4 images + start -> http://localhost:8501
docker compose ps                                 # status of the 4 services (all "healthy")
docker compose logs -f backend                    # follow one service's logs
docker compose exec rag python -m pytest          # run a service's tests inside its container
docker compose exec backend python evaluate.py    # evaluate the agent
docker compose down          # stop (data stays)  |  docker compose down -v   # stop + delete the data
```

<div dir="rtl">

> أول `up` بياخد وقت: بيبني الـ 4 images، والـ `rag` بينزّل موديل `bge-small` (~67MB) ويعمل index لـ 240 chunk. بعد كده كل حاجة بتقوم في ثواني. موديل `Qwen3` (~1.1GB) بيتنزل أول ما الطالب يرفع أول ملف.

---

## 5. ملفات الإعدادات

| الملف | مهمته |
|---|---|
| `*/requirements.txt` | باكدجات كل service لوحدها. `frontend`: `streamlit` و `httpx`. `backend`: `fastapi` و `langchain-groq` و `langgraph` و `langchain-mcp-adapters` و `ddgs` و `langsmith`. `rag`: `fastapi` و `langchain-chroma` و `fastembed` و `pypdf` و `python-pptx` و `python-docx`. `mcp_server`: `mcp>=1.24,<2` (لأن v2 غيّر اسم FastMCP). وكلهم فيهم `pytest` |
| `.env.example` | template للـ keys: `GROQ_API_KEY` (إجباري)، و `LANGSMITH_*` (اختياري للـ tracing)، و `LLM_MODEL` (اختياري) |
| `.env` | الـ keys الحقيقية. **سري**: متسجّل في `.gitignore`، ومش بيدخل أي image |
| `.gitignore` | `.venv/` و `.env` والـ caches والداتا المحلية |
| `frontend/.streamlit/config.toml` | Streamlit من غير browser (headless)، ولون الـ theme `#14B8A6` (DotPy teal) |

---

## 6. الـ Tests

**15 test**، كل service الـ tests بتاعتها جوه فولدرها، و**مش محتاجين API key ولا internet**: الـ LLM fake، و Groq متعمله mock، والـ embeddings fake. التشغيل: `python -m pytest` جوه فولدر الـ service، أو `docker compose exec <service> python -m pytest`.

| الملف | بيختبر إيه |
|---|---|
| `backend/tests/test_agent.py` (5) | الـ agent بينده tool وبعدين يجاوب، والـ **loop cap** بيجبره يجاوب بعد 5 rounds، وtool مش موجود بيرجع `ERROR` بدل crash، و `build_context` بيحتفظ بآخر 2 turns، والـ stream بيطلّع events الـ tool والنص |
| `backend/tests/test_voice.py` (3) | `clean_for_speech` بيشيل الـ citations والـ URLs، و `join_wavs` مابيضيعش audio، و `speak` بيقسم النص العربي لأجزاء ≤ 200 حرف ويختار الصوت العربي |
| `rag/tests/test_rag.py` (5) | الكورس فيه 20 ملف على الأقل، والـ contextual chunks، والـ citation labels (`p.9` لأن الـ page بيبدأ من 0)، ودورة ملفات الطالب (إضافة ثم استبدال ثم حذف، والملف الفاضي مايتحفظش)، وكل collection بالموديل بتاعها |
| `mcp_server/tests/test_server.py` (2) | الـ notes بتتحفظ وتتلاقي، و `quiz_me` بيستخدم flashcards الـ topic، و `progress` صح |

---

## 7. الداتا

### 7.1 `rag/course/`: مادة الكورس (الـ RAG corpus)

ده "مخ" الـ RAG: الملفات اللي البوت بيجاوب منها، ومنسوخة جوه الـ image بتاع الـ `rag`. فيه **27 ملف** (178 صفحة/slide بتبقى 240 chunk):
- `Session_01..09_Presentation.pptx`: سلايدات الـ 9 سيشنز.
- `Session_01..08_Task.pdf` و `Session_09_Graduation_Project.pdf`: الـ tasks ومتطلبات المشروع.
- `DotPy_LLM_Track_Overview.md`: نظرة عامة على الـ track.
- أكواد الكورس (البوت بيستشهد بيها كأمثلة، ومش بتتعمل import):

| الملف | السيشن | المحتوى |
|---|---|---|
| `sentiment_lstm.py` | 01 | sentiment classification بـ LSTM في PyTorch |
| `attention_from_scratch.py` | 02 | `scaled_dot_product_attention` و `MultiHeadAttention` و `EncoderBlock` من الصفر |
| `huggingface_playground.py` | 03 | Hugging Face pipelines و fine-tune صغير |
| `langchain_chatbot.py` | 04 | chatbot بـ memory و JSON extractor بـ Pydantic |
| `rag_pdf_qa.py` | 05 | RAG بسيط على PDF بـ LangChain و Chroma |
| `langgraph_research_agent.py` | 06 | research agent بـ LangGraph |
| `mcp_notes_server.py` / `mcp_agent_client.py` | 08 | MCP server بسيط، و agent بيستخدمه |

### 7.2 الـ Volumes (داتا وقت التشغيل)

| الـ Volume | فيه إيه |
|---|---|
| `rag-data` | `/data/chroma`: الـ Chroma database (الكورس + ملفات الطالب)، و `/data/models`: موديلات FastEmbed (BGE ~67MB و Qwen3 ~1.1GB) |
| `mcp-data` | `/data/study_data.json`: الـ notes والـ flashcards |

---

## 8. ملفات العرض والتوثيق

| الملف | مهمته |
|---|---|
| `README.md` | الدليل الكامل: الفكرة، والـ architecture، والتشغيل، و LangSmith، والـ lessons learned، والـ troubleshooting، و demo script |
| `DOCUMENTATION.md` / `.pdf` | الملف ده: مرجع سريع لكل ملف ودوره، ولازمة Docker |
| `slides/DotPy_Study_Buddy_Presentation.pptx` | برزنتيشن الـ graduation project |
| `assets/*.png` | screenshots للـ app بتظهر في الـ README |

---

## 9. إزاي الـ Services بتكلم بعض (ملخص)

</div>

```
frontend/app.py ──HTTP──► backend/main.py
                            ├── /transcribe, /speak ──► voice.py ──► Groq (Whisper / Orpheus)
                            ├── /chat ──► agent.py (LangGraph + Groq LLM)
                            │               ├── search_course / search_my_files ──HTTP──► rag/main.py ──► rag.py ──► Chroma
                            │               ├── web_search ──► DuckDuckGo
                            │               └── MCP tools ──HTTP (streamable)──► mcp_server/server.py ──► study_data.json
                            └── /files ──HTTP──► rag/main.py  (upload / list / delete)

config.py   ◄── read by agent.py, voice.py, main.py, evaluate.py      (backend)
evaluate.py ──► agent.build_agent()  +  LLM-as-judge  ──► LangSmith (optional)
tests/      ──► one folder per service, with fakes and mocks
```

<div dir="rtl">

**القاعدة العامة:** كل service ليها مسؤولية واحدة. الـ `frontend` بيعرض، والـ `backend` بيفكر ويتكلم ويسمع، والـ `rag` بيعرف (الكورس وملفاتك)، والـ `mcp_server` بيفتكر (notes و flashcards). كل واحدة في فولدرها، بالـ `Dockerfile` والـ `.dockerignore` والـ `requirements.txt` والـ tests بتوعها، والـ `docker-compose.yml` بيشغّلهم مع بعض.

</div>
