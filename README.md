# 🕸️ LangGraph & Multi-Agent Systems: Course Notebooks and Projects

My working notes and projects for building **stateful, agentic LLM applications** with LangGraph, plus a CrewAI comparison.

## 📂 Structure
| Folder / file | Contents |
|---|---|
| `basics/1_basics.ipynb` | StateGraph fundamentals |
| `basics/2_Pydantic.ipynb`, `2_graph_with_condition.ipynb` | Structured output and conditional edges |
| `basics/3_short_term_memory.ipynb`, `long_term_memory.ipynb` | Checkpointers and long-term memory stores |
| `basics/4_X_post_generator_workflow.ipynb` | Evaluator–optimizer loop |
| `basics/11_multiagent.ipynb` | **Multi-agent graph**: research agent (Tavily) + chart-generator agent (Python REPL) with routing |
| `crewai_projects/app.py` | The same idea in **CrewAI**: research crew with Serper search, using Groq via LiteLLM |
| `tiffuh_notes/` | Practice notebooks and a multi-agent script |

## 🛠 Tech stack
LangGraph · LangChain · CrewAI · Groq / OpenAI · Tavily · Serper · MCP · Postgres checkpointer (psycopg) · uv

## 🚀 Setup
```bash
uv sync                      # or: pip install -e .
cp .env.example .env         # add GROQ_API_KEY, OPENAI_API_KEY, TAVILY_API_KEY, SERPER_API_KEY, LANGCHAIN_API_KEY
jupyter notebook basics/
```

## 👩‍💻 Author
**Yamuna H**: Python & GenAI Educator · [GitHub](https://github.com/yamunah96) · [LinkedIn](https://www.linkedin.com/in/yamunahgowda/)
