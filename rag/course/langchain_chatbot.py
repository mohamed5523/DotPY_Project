"""
Session 4 · DotPy LLM Track
Minimal LangChain chatbot with buffer memory and a JSON extractor chain.
    pip install langchain langchain-openai langchain-community pydantic
Set your key:  export OPENAI_API_KEY=...
Or swap ChatOpenAI for any other provider.
"""
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.4)

# ------------------------------------------------------------------
# 1. Simple one-shot chain
# ------------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise AI tutor for the DotPy course."),
    ("user", "Explain {topic} in 3 short bullets."),
])
chain = prompt | llm | StrOutputParser()
print(chain.invoke({"topic": "positional encoding"}))

# ------------------------------------------------------------------
# 2. Chat with buffer memory (kept manually — simple and explicit)
# ------------------------------------------------------------------
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are DotPyBot, a friendly AI teaching assistant."),
    MessagesPlaceholder("history"),
    ("user", "{message}"),
])
chat_chain = chat_prompt | llm | StrOutputParser()

history = []
def chat(user_msg):
    reply = chat_chain.invoke({"history": history, "message": user_msg})
    history.append(HumanMessage(content=user_msg))
    history.append(AIMessage(content=reply))
    return reply

print(chat("Hi, my name is Mohammed. What is a transformer?"))
print(chat("What was my name again?"))   # should remember

# ------------------------------------------------------------------
# 3. Structured extraction with Pydantic
# ------------------------------------------------------------------
class Movie(BaseModel):
    title: str = Field(description="the film title")
    year: int = Field(description="release year")
    genres: list[str] = Field(description="list of genres")

parser = JsonOutputParser(pydantic_object=Movie)
extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract movie info as JSON only. Follow this schema strictly.\n{schema}"),
    ("user", "{text}"),
]).partial(schema=parser.get_format_instructions())

extract_chain = extract_prompt | llm | parser
print(extract_chain.invoke({"text":
    "Inception, released in 2010, is a science-fiction thriller directed by Christopher Nolan."}))
