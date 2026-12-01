
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

load_dotenv()


# Model Setup - Google Gemini
"""llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0,
    thinking_budget=0,      # ba thinking_level="low", version e ja cholbe
    max_retries=2,
)"""

#Model Setup - Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)

""" Model Setup - Hugging Face Inference Providers (OpenAI-compatible router)
# Token: https://huggingface.co/settings/tokens  ->  put it in .env as HF_TOKEN
HF_MODEL = os.getenv("HF_MODEL", "openai/gpt-oss-120b:fastest")

llm = ChatOpenAI(
    model=HF_MODEL,
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
    temperature=0,
    max_tokens=2500,
    max_retries=3,
)
"""

# 1st Agent - Search Agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )


# 2nd Agent - Reader Agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# Writer Chain
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports."
    ),
    (
        "human",
        """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# Critic Chain
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a sharp and constructive research critic. Be honest and specific."
    ),
    (
        "human",
        """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()
