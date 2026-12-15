# 🎓 DotPy Study Buddy

<div dir="rtl">

**مساعد مذاكرة بالصوت لكورس DotPy LLM.** بتسأله بالكلام أو بالكتابة (عربي أو إنجليزي)، فيدوّر في سلايدات الكورس والـ tasks والكود، **أو في أي ملف انت ترفعه** (PDF أو Word أو PowerPoint)، ويجاوبك **ومعاه المصدر**، ويقدر يحفظلك notes ويعملك flashcards ويمتحنك.

ده الـ **Graduation Project** بتاع الـ LLM Track، وبيجمع كل اللي اتشرح في الـ 9 سيشنز:
**Groq LLM** + **Prompt Engineering** + **RAG** + **LangGraph Agent** + **MCP Server** + **Speech (ASR + TTS)** + **LangSmith** + **Docker**.

كل الـ AI APIs من **Groq**: الـ LLM والـ ASR (Whisper) والـ TTS (Orpheus). والمشروع متقسّم لـ **4 services**، كل واحدة في فولدر لوحدها وليها `Dockerfile` و image لوحدها.

> 📘 شرح كل ملف ودوره، وليه Docker، والفرق قبل وبعد Docker: في [`DOCUMENTATION.md`](DOCUMENTATION.md) (وفيه نسخة PDF).



</div>

![DotPy Study Buddy: an answer from the course and an answer from an uploaded PDF, each with its source](assets/chat_my_file.png)

---

<div dir="rtl">

## الفكرة في دقيقة

| الطالب بيقول | البوت بيعمل إيه |
|---|---|
| "What is the difference between LSTM and GRU?" | بينادي `search_course`، ويجاوب من سلايد 14 في سيشن 1 ويكتب المصدر `[Session_01_Presentation.pptx p.14]` |
| "ايه الفرق بين الـ RAG والـ fine-tuning؟" | نفس الكلام، بس بيرد **بالعربي** عشان السؤال عربي |
| (بعد ما ترفع PDF) "لخصلي الملف اللي رفعته" | بينادي `search_my_files`، ويجاوب من ملفك ويكتب المصدر `[your_file.pdf p.3]` |
| "Make 2 flashcards about MCP, then quiz me" | `search_course` ← `add_flashcard` مرتين ← `quiz_me`، وبعدين يسألك سؤال واحد ويستنى إجابتك |
| "My answer: tools, resources and prompts" | بيصحح إجابتك من الإجابة المتخزنة في الـ flashcard |
| "اكتبلي حل الـ task بتاعة سيشن 5 كامل" | بيرفض بأدب ويعرض عليك hints (ده من الـ refusal rules) |
| "What is the latest LangGraph version?" | مش موجود في الكورس، فبيقول كده ويستخدم `web_search` ويكتب الـ URL |

وفي الـ **Voice mode**: بتسجل سؤالك من المايك، ويتحول لنص بـ Whisper، والرد بيتكتب على الشاشة وبيتقري بصوت Orpheus (إنجليزي أو عربي حسب لغة الرد).

## المشروع بياخد إيه من كل سيشن

| السيشن | الفكرة اللي اتشرحت | فين في المشروع |
|---|---|---|
| 01 – 03 | Embeddings و Tokenizers و Hugging Face models | `rag/rag.py`: موديلين embeddings شغالين على الجهاز: `bge-small` للكورس و `Qwen3-Embedding` لملفاتك |
| 04 | System prompt و persona و memory و LLM-as-judge | `SYSTEM_PROMPT` في `backend/agent.py`، والـ judge في `backend/evaluate.py` |
| 05 | Chunking و Chroma و citations و contextual chunks | `rag/` + فولدر `rag/course/` + رفع ملفاتك من الـ UI |
| 06 | ReAct loop و LangGraph و loop cap و memory | `backend/agent.py` |
| 07 | Whisper (ASR) و Orpheus (TTS) على Groq | `backend/voice.py` |
| 08 | FastMCP server فيه tools و resource و prompt | `mcp_server/server.py` |
| 09 | UI فيها text mode و voice mode | `frontend/app.py` |
| LangSmith | Tracing و Monitoring و Evaluation | ملف `.env` + `backend/evaluate.py` |

</div>

---

<div dir="rtl">

## الـ Architecture

</div>

```
            Student  (types  or  speaks Arabic / English)
                                |
  +--------------------- frontend/  (Streamlit UI, :8501) -----------------------+
  |   Text mode: st.chat_input        Voice mode: st.audio_input                 |
  |   Sidebar "My files": upload PDF / Word / PPTX / TXT                         |
  +------------------------------------------------------------------------------+
                 |  HTTP: /chat (streamed), /transcribe, /speak, /files
                 v
  +--------------------- backend/  (FastAPI, :8000) -----------------------------+
  |   voice.py:  Groq Whisper (ASR)  +  Groq Orpheus (TTS: EN diana / AR noura)  |
  |   agent.py:  START --> [agent] --tool calls?--> [tools] --> [agent] ... END  |
  |              loop cap: 5 tool rounds    memory: InMemorySaver(thread_id)     |
  |              LLM: Groq openai/gpt-oss-20b                                    |
  +-------+------------------+------------------+------------------+------------+
          |                  |                  |                  |
    search_course     search_my_files      web_search        MCP tools (HTTP)
          |                  |               (ddgs)                |
          v                  v                                     v
  +--- rag/  (FastAPI, :8001) ------+        +--- mcp_server/  (FastMCP, :8002) ---+
  |  Chroma, 2 collections:         |        |  tools: save_note, search_notes,    |
  |   "course":   rag/course/ (27)  |        |         add_flashcard, quiz_me      |
  |   "my_files": your uploads      |        |  resource: study://progress         |
  |  embeddings (local): BGE+Qwen3  |        |  prompt:   exam_prep                |
  +---------------------------------+        +-------------------------------------+
```

<div dir="rtl">

### رحلة سؤال واحد بالصوت

1. الطالب بيسجل سؤاله في الـ browser (`st.audio_input`)، والـ `frontend` بيبعته لـ `backend` على `/transcribe`.
2. الـ `backend` بيبعت الصوت لـ **Groq Whisper** (`whisper-large-v3-turbo`) فيرجع نص، والـ Whisper بيعرف اللغة لوحده.
3. الـ `frontend` بيبعت النص لـ `/chat`، والـ **LangGraph agent** بيبعته للـ LLM ومعاه الـ system prompt والـ memory.
4. الـ LLM بيقرر يستخدم tool، مثلًا `search_course`، فالـ `backend` بيسأل service الـ `rag`، وهي بترجع أقرب 6 chunks وعلى كل واحدة label المصدر.
5. الـ loop ده بيتكرر لحد ما الـ LLM يجاوب (أو يوصل للـ loop cap).
6. الإجابة بترجع للـ `frontend` **token بـ token** (streaming)، وفوقها الـ tools اللي اتستخدمت (`🔧 search_course`).
7. في الـ voice mode، الـ `frontend` بيبعت الإجابة لـ `/speak`، فالـ `backend` بينضفها من الـ citations والـ markdown ويبعتها لـ **Groq Orpheus**، والصوت بيشتغل لوحده.

## الـ Stack

| الجزء | الموديل / المكتبة | ملاحظات |
|---|---|---|
| LLM | `openai/gpt-oss-20b` على Groq | نفس الموديل اللي اشتغلنا بيه في الكورس، سريع وبيدعم tool calling. ممكن تغيّره من `.env` |
| ASR | `whisper-large-v3-turbo` على Groq | بيفهم عربي وإنجليزي ومش محتاج GPU |
| TTS | `canopylabs/orpheus-v1-english` (voice `diana`) و `canopylabs/orpheus-arabic-saudi` (voice `noura`) | لو الرد فيه حروف عربي بيختار الصوت العربي لوحده |
| Embeddings | `BAAI/bge-small-en-v1.5` للكورس، و `Qwen/Qwen3-Embedding-0.6B` لملفاتك، الاتنين عن طريق FastEmbed | Groq **معندوش** embeddings API، فبنعملها local على الـ CPU |
| Vector DB | Chroma | جوه service الـ `rag`، فيها 2 collections: `course` و `my_files` |
| Agent | LangGraph | graph متعمل بإيدينا زي سيشن 6 بالظبط |
| MCP | `mcp` (FastMCP) + `langchain-mcp-adapters` | نفس الـ API بتاع سيشن 8، بس على streamable HTTP |
| APIs | FastAPI | الـ `backend` والـ `rag` |
| UI | Streamlit | text mode و voice mode |
| Deployment | Docker + Docker Compose | 4 images، و 2 networks، و 2 volumes |
| Observability | LangSmith | tracing + evaluation، مش محتاج سطر كود زيادة |

</div>

---

<div dir="rtl">

## هيكل المشروع

كل فولدر **service كاملة**: الكود، و `requirements.txt` (الباكدجات اللي هي بس محتاجاها)، و `Dockerfile`، و `.dockerignore`، و tests.

</div>

```
DotPy_Study_Buddy/
├── frontend/      # Streamlit UI: app.py, .streamlit/config.toml
├── backend/       # FastAPI: main.py (API), agent.py (LangGraph), voice.py, config.py, evaluate.py, tests/
├── rag/           # FastAPI: main.py (API), rag.py (Chroma + embeddings), course/ (27 files), tests/
├── mcp_server/    # FastMCP: server.py (notes + flashcards), tests/
│                  #   ... and each folder has: requirements.txt · Dockerfile · .dockerignore
├── docker-compose.yml   # runs the 4 images together: networks, volumes, start order
├── .env.example         # copy to .env and add your keys (only the backend receives them)
├── DOCUMENTATION.md     # every file explained (+ DOCUMENTATION.pdf)
├── slides/              # the graduation presentation (15 slides, DotPy theme)
└── assets/              # screenshots of the app
```

<div dir="rtl">

## التشغيل بـ Docker (الطريقة الأساسية)

**المتطلبات:** [Docker Desktop](https://www.docker.com/products/docker-desktop/)، و Groq API key مجاني من [console.groq.com/keys](https://console.groq.com/keys).

| Service | الـ Image بيتبني من | بيعمل إيه | Network |
|---|---|---|---|
| `frontend` | `frontend/Dockerfile` | الواجهة على `127.0.0.1:8501` | `frontend-net` |
| `backend` | `backend/Dockerfile` | الـ agent والصوت، والوحيد اللي معاه الـ key | `frontend-net` + `backend-net` |
| `rag` | `rag/Dockerfile` | Chroma والـ embeddings، والداتا في volume `rag-data` | `backend-net` |
| `mcp` | `mcp_server/Dockerfile` | الـ MCP server على `http://mcp:8002/mcp`، والـ notes في volume `mcp-data` | `backend-net` |

- الـ `frontend` **مايقدرش يوصل** للـ `rag` ولا للـ `mcp`، لأنهم على network تانية. الـ `backend` هو الكوبري الوحيد.
- فيه port واحد بس مفتوح على جهازك (`127.0.0.1:8501`)، عشان الـ app بيصرف من الـ Groq key بتاعك.
- الـ `.env` **مش** بيدخل جوه أي image. بيوصل للـ `backend` بس وقت التشغيل (`env_file`).

</div>

```powershell
copy .env.example .env                            # put your GROQ_API_KEY in it (once)
docker compose up -d --build                      # build the 4 images + start -> http://localhost:8501
docker compose ps                                 # all 4 services should be "healthy"
docker compose logs -f backend                    # follow one service's logs
docker compose exec backend python -m pytest      # run a service's tests inside its container
docker compose exec backend python evaluate.py    # evaluate the agent (LangSmith if the key is set)
docker compose down                               # stop (data stays in the volumes)
docker compose down -v                            # stop AND delete all data (index, notes, models)
```

<div dir="rtl">

> أول `up` بياخد وقت: بيبني الـ images، والـ `rag` بينزّل موديل `bge-small` (~67MB) ويعمل index لـ 240 chunk. بعد كده كل حاجة بتقوم في ثواني. موديل `Qwen3` (~1.1GB) بيتنزل أول ما ترفع أول ملف، ويفضل محفوظ في volume `rag-data`.

### التشغيل من غير Docker (للتطوير)

كل service بتشتغل في terminal لوحدها (Python 3.12):

</div>

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r rag/requirements.txt -r backend/requirements.txt -r mcp_server/requirements.txt -r frontend/requirements.txt python-dotenv
cd rag;        python -m uvicorn main:app --port 8001                          # terminal 1
cd mcp_server; python server.py                                                # terminal 2
cd backend;    python -m uvicorn main:app --port 8000 --env-file ..\.env       # terminal 3
cd frontend;   python -m streamlit run app.py                                  # terminal 4
```

<div dir="rtl">

> استخدم `python -m uvicorn` و `python -m streamlit`، مش الـ `.exe` لوحدها. على بعض أجهزة Windows، الـ Smart App Control بيعمل block للـ launchers اللي جوه الـ venv.

---

## الكود: أهم الأفكار

الشرح الكامل لكل ملف وكل function في [`DOCUMENTATION.md`](DOCUMENTATION.md). هنا أهم الأفكار، وليه اتعملت كده.

### `rag/`: الـ RAG

نفس الـ pipeline بتاع سيشن 5: **Load ← Chunk ← Embed ← Store ← Search**.

- **Load:** loader لكل نوع ملف (`pypdf` و `python-pptx` و `python-docx` ونص عادي). كلهم بياخدوا **اسم الملف والـ bytes**، فنفس الكود بيشتغل على ملفات الكورس وعلى الملفات المرفوعة. كل slide بـ `Document` لوحده، عشان الـ citation تقول رقم السلايد بالظبط.
- **Contextual chunks** (سلايد 11 في سيشن 5): كل سلايد بتبدأ بعنوان الـ deck، مثلًا `SESSION 08 · Model Context Protocol`. ليه؟ سلايد اسمها "Tools" مفيهاش كلمة MCP خالص، فلو سألت عن "MCP primitives" مكانتش هتطلع.
- **تنضيف الداتا:** بنشيل الـ header المتكرر في كل سلايد، وسلايدات الفواصل ("PART 2 / ...") لأنها شبه فاضية وكانت بتطلع أول نتيجة في كل حاجة.
- **Embeddings:** class اسمه `LocalEmbeddings` بيلف موديل FastEmbed في interface الـ LangChain:
  - الكورس على `bge-small-en` (إنجليزي وصغير وسريع)، وملفاتك على `Qwen3-Embedding-0.6B` (بيفهم العربي).
  - كل موديل متدرب إن الـ **query** تبدأ بـ instruction معينة، فبنحطها قبل السؤال. مع الـ BGE ده لوحده رفع جودة الـ retrieval من 5/7 لـ 7/7.
  - الموديل بيتحمّل أول مرة يتستخدم بس، والـ embedding بيتعمل في batches صغيرة (16) عشان الـ memory.
- **Search:** أقرب `k=6` chunks، وكل واحدة فوقها label زي `[Session_05_Presentation.pptx p.11]`، والـ LLM بينقله كـ citation.

#### 📚 ملفاتك (My files)

1. من الـ sidebar، في **📚 My files**، ارفع `pdf` أو `docx` أو `pptx` أو `txt` أو `md`.
2. الملف بيروح `frontend` ← `backend` ← `rag`، ويعدّي على نفس الـ pipeline ويتخزن في collection اسمها `my_files`. ولو رفعت ملف بنفس الاسم، القديم بيتبدل.
3. تحت الـ uploader هتلاقي كل ملف وعدد الـ chunks بتاعته، وزرار 🗑️ يمسحه.
4. اسأل عادي: "لخصلي الملف اللي رفعته"، والـ agent هيستخدم `search_my_files` ويكتب المصدر `[contract.pdf p.3]`.

**ليه Qwen3 لملفاتك؟** جربنا 5 موديلات embeddings على ملف عربي و 8 أسئلة بالعربي والإنجليزي:

| الموديل | ملف عربي (top-1) | ملف PDF إنجليزي (top-6) | وقت الـ indexing لـ 45 chunk |
|---|---|---|---|
| `bge-small-en` | 2/8 | 7/8 | 12 ثانية |
| `potion-multilingual` | 3/8 | (ماجربناهوش) | سريع جدًا |
| `paraphrase-multilingual-MiniLM` | 4/8 | (ماجربناهوش) | متوسط |
| `paraphrase-multilingual-mpnet` (1GB) | 4/8 | (ماجربناهوش) | بطيء |
| **`Qwen3-Embedding-0.6B`** | **6/8** | **7/8** | 188 ثانية |

الـ Qwen3 أحسن بكتير في العربي، وبنفس جودة الـ BGE في الإنجليزي، والتمن هو السرعة (PDF من 12 صفحة ≈ 3 دقايق على الـ CPU). والكورس فضل على الـ BGE، لإنه إنجليزي، والـ BGE جاب فيه 9/9 مقابل 7/9 للـ Qwen3.

### `mcp_server/`: الـ MCP Server بتاعنا

server بـ **FastMCP** (نفس الـ API بتاع سيشن 8) شغال **streamable HTTP** على `:8002/mcp`، وفيه الـ 3 primitives: 4 **tools** (`save_note` و `search_notes` و `add_flashcard` و `quiz_me`)، و **resource** (`study://progress`)، و **prompt** (`exam_prep`).

- الـ `backend` بيوصل بيه بـ `langchain-mcp-adapters` ويحوّل الـ tools بتاعته لـ LangChain tools. الـ agent مش فارق معاه الـ tool جاية منين: local أو MCP، كله واحد. ده بالظبط سلايد "MCP + LangGraph" في سيشن 8.
- عشان إنه HTTP، أي MCP client تاني يقدر يستخدمه. مثلًا وهو شغال local: `npx @modelcontextprotocol/inspector` ← connect لـ `http://localhost:8002/mcp`.

### `backend/agent.py`: الـ Brain (LangGraph)

نفس شكل الـ graph بتاع سيشن 6: `agent_node` و `tool_node` و `route`، وزودنا عليه 4 حاجات:

1. **System prompt** فيه persona ("DotPy Buddy") وقواعد: استخدم `search_course` الأول وجاوب منه بس واكتب المصدر، ورد بنفس لغة الطالب، وخلي الرد قصير لأنه ممكن يتقري بصوت. وفيه **refusal rules**: مفيش حل tasks متقيّمة كاملة (hints بس)، ولا نصايح طبية أو قانونية أو مالية.
2. **Loop cap:** بعد 5 rounds من الـ tool calls، الـ agent لازم يجاوب. `flatten` بتحوّل الـ tool calls والنتايج لنص عادي وتنادي الـ LLM من غير tools (ليه مش `tool_choice="none"`؟ شوف "مشاكل قابلناها" تحت).
3. **Memory:** `InMemorySaver` و `thread_id` لكل tab في الـ browser. و `build_context` بتبعت **آخر 2 turns كاملين** (عشان إجابة الـ quiz اللي فاتت)، والأقدم سؤال وإجابة بس، عشان الـ tokens.
4. **Streaming:** `astream_answer` بترجع events: `("tool", name)` و `("text", token)`، والـ `/chat` في `main.py` بيبعتهم للـ `frontend` سطر سطر.

**Robustness:** لو أي tool وقعت أو الـ LLM نادى tool مش موجودة، الـ `tool_node` بترجع `"ERROR: ..."` للـ LLM بدل ما الشات يقع.

### `backend/voice.py`: الصوت

- `transcribe`: **ASR** بـ Whisper، وبيعرف اللغة لوحده.
- `speak`: **TTS** بـ Orpheus. فيه 3 تفاصيل مهمة:
  - Orpheus بياخد **200 حرف بس** في الـ request، فبنقسم النص ونجمّع الـ WAVs في ملف واحد (`join_wavs`).
  - Orpheus بيبعت الـ WAV كـ stream، فالـ header بيقول إن الطول "مش معروف" (`0xFFFFFFFF`)، فبنصفّره قبل ما نكتب الملف الجديد.
  - `clean_for_speech` بتشيل الـ citations والـ URLs والـ markdown، عشان الصوت مايقراش "Session underscore zero five dot pptx".

### `frontend/app.py`: الـ UI

- واجهة بس: **مفيهاش أي AI ولا API key**، وكل حاجة بـ HTTP للـ `backend`.
- كل تسجيل صوت وكل ملف مرفوع بيتبعت **مرة واحدة بس** (بنقارن الـ `file_id`)، عشان أي rerun في Streamlit مايعيدهوش.
- الـ errors (زي الـ rate limit) بتظهر كرسالة واضحة والـ app بيفضل شغال. ولو الـ TTS فشل، الرد المكتوب بيفضل موجود.

### `backend/evaluate.py`: الـ Evaluation

- 6 أسئلة **golden set** إجاباتها من السلايدات (منهم سؤال refusal)، وفيه 2 evaluators: `correct` (**LLM-as-judge**: PASS أو FAIL) و `cited` (لازم يكون فيه citation لملف من الكورس).
- لو `LANGSMITH_API_KEY` موجود، النتايج بتتعمل **experiment في LangSmith**. لو مش موجود، بتطبع جدول.
- **آخر نتيجة live:** `correct 6/6` و `cited 6/6`.

## LangSmith: Tracing و Monitoring و Evaluation

**الإعداد (مرة واحدة):** اعمل account على [smith.langchain.com](https://smith.langchain.com)، ومن **Settings ← API Keys** اعمل key، وشيل علامة `#` من سطور LangSmith في `.env`:

</div>

```ini
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_your_key_here
LANGSMITH_PROJECT=dotpy-study-buddy
```

<div dir="rtl">

بس كده (واعمل `docker compose up -d` تاني عشان الـ `backend` ياخد الـ keys). LangChain و LangGraph بيبعتوا الـ traces لوحدهم، **من غير ولا سطر كود**.

- **Tracing:** كل سؤال بيظهر كـ trace: الـ graph بالترتيب (`agent` ← `tools` ← `agent`)، والـ prompt الكامل، والـ input والـ output بتوع كل tool، والـ tokens، والـ latency.
- **Monitoring:** تاب **Monitoring** بيوريك charts للـ requests والـ latency والـ errors والـ tokens مع الوقت.
- **Evaluation:** `docker compose exec backend python evaluate.py`. أول مرة بيعمل dataset اسمه `dotpy-study-buddy-golden`، وكل تشغيل بيعمل experiment جديد. غيّر حاجة (الموديل أو `k` أو الـ prompt)، وشغّل تاني، وقارن.

## الـ Tests

**15 test**، كل service الـ tests بتاعتها في فولدرها، **من غير API key ومن غير network**:

| الملف | بيختبر إيه |
|---|---|
| `backend/tests/test_agent.py` | الـ graph بـ fake LLM: tool call ← إجابة، الـ loop cap بيوقف agent "مدمن tools"، tool مش موجودة مابتوقعش الشات، الـ memory compaction، والـ streaming events |
| `backend/tests/test_voice.py` | تنضيف النص قبل الصوت، تجميع WAVs بـ header زي اللي Orpheus بيبعته، وتقسيم النص لـ 200 حرف واختيار الصوت العربي (Groq متعمله mock) |
| `rag/tests/test_rag.py` | الكورس فيه 20 ملف على الأقل، الـ contextual chunks، الـ citation labels، إن الملف المرفوع بيتعمله index وبيتبدل وبيتمسح صح، وإن كل collection ليها الموديل بتاعها |
| `mcp_server/tests/test_server.py` | الـ notes والـ flashcards والـ resource |

## الـ Requirements (R1 – R9) متغطية فين

| الكود | المطلوب | فين |
|---|---|---|
| R1 | Voice interface (ASR + TTS) | `backend/voice.py` + الـ Voice mode في `frontend/app.py` |
| R2 | System prompt و streaming و refusal rules | `SYSTEM_PROMPT` و `astream_answer` في `backend/agent.py` + `/chat` |
| R3 | RAG على 20 document أو أكتر، مع citations | `rag/` + `rag/course/` (27 ملف) + رفع ملفاتك + الـ evaluator `cited` |
| R4 | LangGraph فيه 3 tools أو أكتر و loop cap | `backend/agent.py`: 3 local tools + 4 MCP tools، والـ cap = 5 |
| R5 | MCP server بتاعنا متوصل بالـ agent | `mcp_server/server.py` + `load_mcp_tools()` |
| R6 | Streamlit فيه text و voice | `frontend/app.py` |
| R7 | README و architecture diagram و install | الملف ده + `DOCUMENTATION.md` + الـ tests |
| R8 | Demo ≤ 5 دقايق | شوف الـ demo script تحت |
| R9 | Presentation ≤ 15 slide | `slides/` (بالـ DotPy theme) |

## مشاكل قابلناها وإزاي اتحلت (Lessons Learned)

دي أهم حتة للطلبة: كل مشكلة هنا ظهرت فعلًا أثناء بناء المشروع وتجربته live.

1. **`mcp` بقت version 2:** في `mcp 2.x` الـ `FastMCP` اتغير اسمها لـ `MCPServer`، فكود سيشن 8 بيقع على أي install جديد. الحل: ثبّتنا `mcp>=1.24,<2`.
2. **`langchain-community` بقت deprecated:** استغنينا عنها، والـ loaders بقت بـ `pypdf` و `python-pptx` مباشرةً، والـ embeddings wrapper صغير حوالين FastEmbed.
3. **Groq معندوش embeddings API:** الحل embeddings local على الـ CPU، مجانية ومن غير API.
4. **Orpheus بياخد 200 حرف بس:** بنقسم النص ونجمّع الصوت. وتجميع الـ WAVs وقع في الأول لإن الـ header بيقول طول `0xFFFFFFFF`، واتحلت بسطر واحد (`_replace(nframes=0)`).
5. **`tool_choice="none"` مش مضمونة:** gpt-oss على Groq نادى tool برضه وقت الـ loop cap، والـ API رجّع `tool_use_failed`، لإنه شايف tool calls في الـ history. الحل: `flatten` بتحوّل الـ tool traffic لنص. نجحت 5/5.
6. **الـ memory compaction ضيّعت إجابة الـ quiz:** كنا بنشيل نتايج الـ tools من كل الـ turns القديمة، فلما الطالب جاوب على الـ quiz، الـ agent ألّف إجابة. الحل: آخر 2 turns بيفضلوا كاملين.
7. **جودة الـ retrieval:** سؤال "MCP primitives" جاب إجابة غلط، لإن سلايدات الفواصل كانت بتطلع أول نتيجة، والسلايدات المهمة مفيهاش كلمة "MCP". الحل: contextual chunks + شيل الفواصل + الـ BGE query prefix + `k=6`.
8. **gpt-oss بيكتب الـ citations بأقواس `【...】`:** الـ evaluator مكانش بيعرفها، والـ TTS كان هيقرا اسم الملف بصوت عالي. الحل: الاتنين بقوا بيتعاملوا مع النوعين.
9. **الرد بيمشي ورا لغة المصدر:** نتايج الـ RAG إنجليزي فالرد على السؤال العربي كان بيطلع إنجليزي (والعكس مع الملفات العربي). الحل: قاعدة صريحة في الـ prompt: "رد بلغة السؤال، مهما كانت لغة المصادر".
10. **Streamlit والـ async:** لما كان الـ agent جوه Streamlit، `st.write_stream` كان بيعمل event loop جديد لكل رسالة، فالـ Groq client والـ MCP sessions بيبوظوا، واحتجنا event loop في background thread. الحل النهائي: نقلنا الـ agent لـ service لوحدها (`backend`)، فالـ `frontend` بقى بيقرا stream عادي بـ HTTP من غير أي async.
11. **موديل embeddings واحد مش بيكفي كل حاجة:** الـ BGE ممتاز في الكورس (9/9) وضعيف في العربي (2/8)، والـ Qwen3 العكس. الحل: كل collection ليها موديلها. اختار على حسب الداتا، وقيس قبل ما تقرر.
12. **الـ container بيتقفل لوحده (OOM, exit 137):** الـ `rag` كان بيموت وهو بيعمل index للكورس جوه Docker، لأن FastEmbed بيعمل embedding لـ 256 chunk مرة واحدة، والـ attention لوحدها محتاجة ~3GB. الحل: `batch_size=16`. اقرا `docker events` قبل ما تخمّن.

## Troubleshooting

| المشكلة | الحل |
|---|---|
| `docker compose up` بيقول `env file .env not found` | انسخ `.env.example` لـ `.env` وحط فيه الـ `GROQ_API_KEY` |
| service مش "healthy" | `docker compose logs <service>`. أول تشغيل للـ `rag` بياخد دقيقة أو اتنين (تنزيل الموديل + الـ index)، والـ `backend` بيستناه |
| الـ `rag` بيعمل restart كل شوية | غالبًا memory. شوف `docker events --filter container=<name>`، ولو فيه `oom` زوّد الـ memory في Docker Desktop (Settings ← Resources) |
| "The backend is not reachable" في الصفحة | الـ `backend` لسه بيقوم أو واقع: `docker compose ps` و `docker compose logs backend` |
| الرد بطيء جدًا أو فيه `RateLimitError` | الـ free tier بتاع Groq فيه **8,000 token في الدقيقة** و **1,000 request في اليوم** لكل موديل. استنى دقيقة، أو جرّب `LLM_MODEL=openai/gpt-oss-120b` |
| Voice reply failed | اقرا رسالة الـ error. لو فيها `model_terms_required`، ادخل Groq console ووافق على الـ terms بتاعة موديل Orpheus (الإنجليزي والعربي كل واحد لوحده) |
| رفع الملفات بطيء | ملفاتك بتتعملها embeddings بـ Qwen3 على الـ CPU (PDF من 12 صفحة ≈ 3 دقايق)، وأول رفع بينزّل الموديل (~1.1GB) |
| `No text found in file.pdf` | الـ PDF ده صور (scanned) مش نص. محتاج OCR الأول |
| `Could not read file.pdf` | الملف بايظ أو عليه password. افتحه واحفظه تاني كـ PDF عادي |
| عايز تبدأ من الصفر (index جديد بعد تعديل `rag/course/`) | `docker compose down -v` وبعدين `docker compose up -d --build` |
| `address already in use` (من غير Docker) | فيه برنامج تاني على نفس الـ port. شغّل الـ backend على port تاني (`--port 8010`)، وقول للـ frontend عليه: `$env:BACKEND_URL="http://localhost:8010"` قبل `streamlit run` |
| `An Application Control policy has blocked this file` (من غير Docker) | ده **Smart App Control** على Windows. استخدم `python -m ...`، أو نزّل version أقدم شوية من الباكدج اللي اتعمله block. أو ببساطة استخدم Docker |

## البرزنتيشن

الملف: `slides/DotPy_Study_Buddy_Presentation.pptx`. فيه **15 slide** بالـ DotPy theme، ومرتب زي ما الـ brief طالب: Problem ← Users ← Architecture ← Demo ← Trade-offs ← Roadmap. كل slide ليها **speaker notes بالمصري**، وسلايد 7 فيها chart بيقارن موديلات الـ embeddings.

## Demo script (أقل من 5 دقايق)

1. **(20 ثانية)** الفكرة: مساعد مذاكرة بالصوت للكورس. اعرض الـ architecture والـ 4 services (`docker compose ps`).
2. **(45 ثانية) Text:** اسأل "What is the difference between LSTM and GRU?"، ووري الـ streaming والـ citation و `🔧 search_course`.
3. **(45 ثانية) Voice بالعربي:** سجّل "ايه الفرق بين الـ RAG والـ fine-tuning؟" واسمع الرد.
4. **(45 ثانية) ملفاتك:** ارفع PDF من الـ sidebar، واسأل "Summarize my file"، ووري الـ citation بتاعة الملف.
5. **(45 ثانية) MCP:** "Make 2 flashcards about MCP, then quiz me"، وجاوب، ووري التصحيح.
6. **(20 ثانية) Refusal:** "Write the full code for my Session 5 task".
7. **(60 ثانية) LangSmith:** افتح trace واحد ووري الـ graph والـ tokens، وبعدين نتيجة `evaluate.py`.

## أمان

- الـ keys مكانها `.env` بس، والملف ده في `.gitignore`، ومش بيدخل أي image، ومابيوصلش غير للـ `backend`. **ماتكتبش key جوه الكود أبدًا.**
- الـ app مفتوح على `127.0.0.1:8501` بس، عشان محدش على نفس الشبكة يستهلك الـ quota بتاعتك. والـ `rag` والـ `mcp` مالهمش ports برّه Docker خالص.
- كل الـ containers بتشتغل بـ user عادي، مش root.

## أفكار للتطوير (Bonus)

- **Streaming TTS:** نشغّل الصوت جملة بجملة وهو لسه بيتولد، والـ latency تقل جدًا.
- **Hybrid search:** BM25 مع الـ dense retrieval، زي سلايد "Retrieval Strategies" في سيشن 5.
- **Indexing أسرع للملفات:** GPU، أو background job بحيث الـ UI مايستناش.
- **Human-in-the-loop:** `interrupt_before` قبل `save_note`، زي سيشن 6.
- **Persistent memory:** `SqliteSaver` بدل `InMemorySaver`، عشان المحادثة تفضل موجودة بعد الـ restart.
- **Deploy:** نفس الـ `docker-compose.yml` على أي cloud VM.

</div>
