# Building Production-Grade Agentic AI Systems

A hands-on Agentic AI learning project featuring LangGraph workflows, Retrieval-Augmented Generation (RAG), LLM evaluation, and practical AI agent applications.

The project brings together three hands-on labs and capstone reference implementations through a unified Streamlit interface.

## Overview

This repository explores the development and evaluation of Agentic AI systems through practical implementations.

### Hands-on Labs

| Lab | Topic | Description |
|---|---|---|
| Lab 1 | LangGraph Research Agent | Build a research agent using planning, research, and synthesis stages. |
| Lab 2 | Retrieval-Augmented Generation | Build a RAG pipeline to retrieve information from course material and generate grounded answers with citations. |
| Lab 3 | LLM Evaluations | Evaluate RAG responses using multiple evaluation metrics and an LLM-as-a-judge approach. |

### Capstone Reference Implementations

| Option | Project | Description |
|---|---|---|
| A | MCQ Generator | Generate multiple-choice questions, answers, distractors, and learning objectives. |
| B | Doubt-Clearing Bot | Answer questions using course material and handle out-of-scope queries. |
| C | Lab Assistant | Provide Socratic hints and check code without directly revealing solutions. |
| D | Code Autograder | Evaluate Python submissions using hidden tests and rubric-based feedback. |

## Tech Stack

- Python
- Streamlit
- LangGraph
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Groq API
- ChromaDB
- Embeddings
- LLM-as-a-Judge Evaluation

## Project Structure

```text
Handson_Session/
│
├── Home.py
├── Lab_1_LangGraph.py
├── Lab_2_RAG.py
├── Lab_3_Evals.py
│
├── Option_A_MCQ.py
├── Option_B_Doubt_Bot.py
├── Option_C_Lab_Assistant.py
│
├── lab1_langgraph/
│   └── research_agent.py
│
├── lab2_rag/
│   ├── build_rag.py
│   ├── query_rag.py
│   ├── data/
│   └── chroma_db/
│
├── lab3_evals/
│   ├── eval_rag.py
│   └── eval_results.json
│
├── capstone_references/
│   ├── option_a_mcq/
│   ├── option_b_doubt_bot/
│   └── option_c_lab_assistant/
│
├── requirements.txt
├── utils.py
└── .gitignore
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/itz-Naziya/spoon_feeding.git
cd spoon_feeding
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get an API key from [Groq Console](https://console.groq.com/).

### 5. Run the application

```bash
streamlit run Home.py
```

Open the local URL displayed in your terminal.

**Requirements:** Python 3.10 or later.

## Learning Outcomes

- Designing agent workflows using LangGraph.
- Understanding state, nodes, and edges in agent architectures.
- Implementing document-based RAG pipelines.
- Working with embeddings and vector databases.
- Evaluating LLM-generated responses.
- Exploring practical AI application architectures.

## Acknowledgements

Developed as part of hands-on learning around building production-grade Agentic AI systems.

---

**Repository:** [spoon_feeding](https://github.com/itz-Naziya/spoon_feeding)