# AXIS — Adaptive Multi-Agent Intelligence

**An intelligent, multi-agent platform for data understanding, processing, analytics, prediction, research, and automated reporting.**

---

## Overview

AXIS (Adaptive Multi-Agent Intelligence) is a modular AI-powered platform designed to simplify and enhance data science workflows through specialised AI agents.

Instead of relying on a single general-purpose assistant, AXIS uses a multi-agent architecture in which individual agents handle specific responsibilities throughout the data analysis lifecycle.

The platform combines Python-based data science capabilities with Large Language Model (LLM) reasoning to provide structured analysis, meaningful explanations, and integrated reporting.

## Key Features

- **Data Understanding:** Interprets dataset structures, summaries, and characteristics.
- **Data Processing:** Supports dataset preparation, cleaning, and transformation.
- **Data Analytics:** Performs descriptive statistics, correlation analysis, distribution analysis, and grouped analysis.
- **Predictive Analytics:** Supports machine learning workflows for regression and classification.
- **Data Visualization:** Generates interactive visualizations using Plotly.
- **Research Intelligence:** Retrieves academic research metadata and available abstracts from OpenAlex and Crossref.
- **Automated Reporting:** Combines outputs from specialised agents into structured analytical reports.

## Multi-Agent Architecture

AXIS is designed around specialised agents, each responsible for a particular stage of the workflow.

| Agent | Responsibility |
|---|---|
| Data Understanding Agent | Understands dataset structure and characteristics. |
| Data Processing Agent | Handles data preparation and cleaning. |
| Analytics Agent | Performs statistical and exploratory analysis. |
| Prediction Agent | Trains and evaluates machine learning models. |
| Visualization Agent | Creates interactive data visualizations. |
| Research Agent | Retrieves and synthesises academic research information. |
| Reporting Agent | Combines agent outputs into comprehensive reports. |

The architecture is modular, allowing individual agents and tools to be developed, tested, and extended independently.

## Technology Stack

### Backend
- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib

### Artificial Intelligence
- Google Gemini API
- Google GenAI SDK
- LangGraph

### Data Infrastructure
- PostgreSQL
- Qdrant

### Testing and Development
- Pytest
- HTTPX
- Git and GitHub

### Frontend
The frontend workspace is developed separately from the backend. Its implementation and integration will evolve alongside the platform.

## Project Structure

```text
AXIS-Adaptive-Multi-Agent-Intelligence/
│
├── backend/
│   ├── app/
│   │   ├── agentic/
│   │   │   ├── agents/
│   │   │   ├── tools/
│   │   │   ├── nodes/
│   │   │   └── workflows/
│   │   │
│   │   └── core/
│   │
│   └── ...
│
├── frontend/
│
├── README.md
└── ...
```

*The directory structure will expand as additional components and integrations are implemented.*

## Getting Started

### Prerequisites

- Python 3.13
- Node.js (for frontend development)
- Git
- Google Gemini API key

Additional infrastructure such as PostgreSQL and Qdrant will be required as their respective components are configured.

### 1. Clone the Repository

```bash
git clone https://github.com/Devinda-38242/AXIS-Adaptive-Multi-Agent-Intelligence.git
```

```bash
cd AXIS-Adaptive-Multi-Agent-Intelligence
```

### 2. Set Up the Backend

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the backend directory and configure the required environment variables.

For example:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Refer to the project's configuration files for the complete list of required settings.

**Important:** Never commit API keys, passwords, or other sensitive credentials to GitHub.

Apply the database migrations before starting the backend (and after pulling schema changes):

```bash
python -m alembic upgrade head
```

The API health endpoint does not check database schema readiness. An outdated database can therefore report healthy while chat persistence fails.

### 4. Run Tests

From the backend directory:

```bash
python -m pytest app/agentic/tools app/agentic/agents -v
```

## Testing

AXIS uses Pytest to validate individual tools and specialised agents.

The current verified test suite covers:

- Prediction tools
- Visualization tools
- Research tools
- Research Agent
- Reporting Agent
- Visualization Agent

The latest verified run completed with **59 passing tests**.

## Development Progress

AXIS is being developed incrementally, with each major component implemented and tested before integration.

Current implemented components include:

- Data understanding
- Data processing
- Analytics
- Predictive analytics
- Data visualization
- Academic research retrieval and synthesis
- Automated analytical reporting

Further development will focus on workflow orchestration, backend integration, persistence, evaluation, and frontend connectivity.

## Development Philosophy

AXIS follows several core engineering principles:

- **Modularity:** Each agent has a clearly defined responsibility.
- **Explainability:** AI-generated interpretations should be grounded in available results.
- **Reliability:** Deterministic Python operations handle data calculations and processing.
- **Transparency:** Errors, limitations, and unavailable information should be communicated clearly.
- **Extensibility:** New agents and tools can be added without redesigning the entire system.
- **Testability:** Individual components are validated through automated tests.

## Project Status

**Active Development**

AXIS is an evolving multi-agent intelligence platform. Features and integrations are implemented progressively, and the repository reflects the current development state.

## Project Ownership

AXIS — Adaptive Multi-Agent Intelligence is an independently developed project, created and maintained by its developer.

The project is continuously evolving through research, experimentation, implementation, and testing.

---

*AXIS — Adaptive Multi-Agent Intelligence*
