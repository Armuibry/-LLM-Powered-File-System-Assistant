# LLM-Powered File System Assistant

A Python application that combines file system tools with LLM function calling to create an intelligent assistant for managing and analyzing resume files. Features **RAG-based resume matching** with semantic search capabilities. Supports **OpenAI**, **Anthropic**, and **Google Gemini** as interchangeable LLM providers.

## Project Structure

```
├── fs_tools.py              # Core file system tools (read, list, write, search)
├── llm_file_assistant.py    # LLM integration with multi-provider support
├── generate_resumes.py      # Script to generate sample resume files
├── resume_rag.py            # RAG system for resume processing and embedding
├── job_matcher.py           # Job matching engine with semantic search
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── resumes/                 # Sample resume files (PDF, DOCX, TXT)
└── chroma_db/              # Vector database storage (created automatically)
```

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate sample resumes

```bash
python generate_resumes.py
```

This creates 10 dummy resume files in the `resumes/` directory (4 PDF, 3 DOCX, 3 TXT).

### 4. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your API key for at least one provider:

| Provider  | Environment Variable | Sign up                              |
| --------- | -------------------- | ------------------------------------ |
| OpenAI    | `OPENAI_API_KEY`     | https://platform.openai.com/api-keys |
| Anthropic | `ANTHROPIC_API_KEY`  | https://console.anthropic.com/       |
| Google    | `GOOGLE_API_KEY`     | https://aistudio.google.com/apikey   |

## Usage

### Run the interactive assistant

```bash
# Use default provider (OpenAI)
python llm_file_assistant.py

# Specify provider and model
python llm_file_assistant.py --provider openai --model gpt-4o-mini
python llm_file_assistant.py --provider anthropic --model claude-sonnet-4-20250514
python llm_file_assistant.py --provider google --model gemini-2.0-flash
```

You can also set defaults in `.env`:

```
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-20250514
```

### Example queries

Once the assistant is running, try these queries:

```
You: List all resumes in the resumes folder
You: Read resume_john_doe.pdf
You: Find resumes mentioning Python experience
You: Create a summary file for resume_john_doe.pdf
You: Which candidates have machine learning skills?
You: List only the PDF resumes
```

Type `quit` or `exit` to stop.

## Quick Start

### One-Time Setup

```bash
# Process all resumes and create vector database
python start_rag.py setup
```

### Find Matching Candidates

```bash
# Basic matching
python start_rag.py match "Senior Python developer with AWS experience"

# Get top 5 matches
python start_rag.py match "Data Scientist with ML experience" -k 5

# Save results to file
python start_rag.py match "Machine Learning engineer" -o matches.json
```

### All Commands

```bash
python start_rag.py help
```

## RAG-Based Resume Matching

### Setup RAG System

First, install the additional dependencies and process your resumes:

```bash
# Install new dependencies (already in requirements.txt)
pip install chromadb sentence-transformers numpy nltk

# Process resumes into the vector database
python resume_rag.py
```

This will:

- Load all resumes from the `resumes/` folder
- Chunk documents intelligently (preserving Education, Experience, Skills sections)
- Generate embeddings using sentence-transformers
- Store in ChromaDB vector database for semantic search

### Job Matching

Use the job matcher to find best candidates for a job description:

```bash
# Direct job description
python job_matcher.py "Looking for a Python developer with 5+ years of experience in machine learning and AWS"

# From file
python job_matcher.py -f job_description.txt -k 5 -o matches.json

# Process resumes and match in one command
python job_matcher.py --process -f job_description.txt -k 10
```

#### Job Matcher Options

- `-k, --top-k`: Number of top matches to return (default: 10)
- `-f, --file`: Treat input as file path instead of direct text
- `-o, --output`: Save results to JSON file
- `--process`: Process resumes before matching

#### Output Format

The job matcher returns structured JSON:

```json
{
  "job_description": "...",
  "top_matches": [
    {
      "candidate_name": "John Doe",
      "resume_path": "resumes/john_doe.pdf",
      "match_score": 92,
      "matched_skills": ["Python", "Machine Learning", "AWS"],
      "relevant_excerpts": ["..."],
      "reasoning": "Strong match for ML experience..."
    }
  ],
  "total_candidates_found": 8,
  "requirements_met": true
}
```

### RAG System Features

- **Intelligent Chunking**: Preserves resume sections (Education, Experience, Skills)
- **Semantic Search**: Uses sentence-transformers for meaning-based matching
- **Hybrid Search**: Combines semantic similarity with keyword matching
- **Smart Filtering**: Filters by experience years, required skills, education level
- **Scoring System**: 0-100 scale with detailed reasoning
- **Metadata Extraction**: Automatically extracts skills, experience, education

### Advanced Usage

```python
# Use as Python module
from resume_rag import ResumeRAGSystem
from job_matcher import JobMatcher

# Initialize RAG system
rag = ResumeRAGSystem()
rag.process_and_store_resumes()

# Match jobs
matcher = JobMatcher()
results = matcher.match_job("Senior Python Developer with ML experience")
print(results)
```

## Architecture

### Part A: File System Tools (`fs_tools.py`)

Four tool functions that operate on the local file system:

| Tool             | Description                                              |
| ---------------- | -------------------------------------------------------- |
| `read_file`      | Read PDF, DOCX, or TXT files and extract text content    |
| `list_files`     | List files in a directory with optional extension filter |
| `write_file`     | Write text to a file, creating directories as needed     |
| `search_in_file` | Case-insensitive keyword search with surrounding context |

Each function returns a structured dict with success/error status. A `TOOLS_SCHEMA` list defines these tools in OpenAI function-calling JSON schema format.

### Part B: LLM Integration (`llm_file_assistant.py`)

The `LLMFileAssistant` class implements an agentic tool-calling loop:

1. User sends a natural language query
2. The LLM decides which tool(s) to call
3. Tools are executed locally and results sent back to the LLM
4. The LLM generates a final natural language response
5. Steps 2-4 repeat if the LLM needs multiple tool calls

The same tool definitions are adapted to each provider's format automatically. Switching providers requires only changing the `--provider` flag or `LLM_PROVIDER` env var.

## Dependencies

- **openai** -- OpenAI Python SDK
- **anthropic** -- Anthropic Python SDK
- **google-genai** -- Google Generative AI SDK
- **PyPDF2** -- PDF text extraction
- **python-docx** -- DOCX text extraction
- **reportlab** -- PDF generation (for sample data)
- **python-dotenv** -- Load `.env` files
- **chromadb** -- Vector database for semantic search
- **sentence-transformers** -- Hugging Face embeddings
- **numpy** -- Numerical operations
- **nltk** -- Natural language processing for chunking
