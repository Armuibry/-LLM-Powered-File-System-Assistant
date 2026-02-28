"""
fs_tools.py — Core File System Tools for the LLM-Powered File System Assistant.

Provides four tool functions for reading, listing, writing, and searching files,
along with a TOOLS_SCHEMA list describing each tool in OpenAI function-calling format.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import PyPDF2
import docx


# ---------------------------------------------------------------------------
# Tool Functions
# ---------------------------------------------------------------------------

def read_file(filepath: str) -> dict:
    """Read a file (PDF, DOCX, or TXT) and return its text content with metadata."""
    try:
        path = Path(filepath)
        if not path.exists():
            return {"success": False, "error": f"File not found: {filepath}"}
        if not path.is_file():
            return {"success": False, "error": f"Not a file: {filepath}"}

        extension = path.suffix.lower()
        content = ""

        if extension == ".pdf":
            content = _read_pdf(path)
        elif extension == ".docx":
            content = _read_docx(path)
        elif extension in (".txt", ".md", ".csv", ".json", ".log"):
            content = path.read_text(encoding="utf-8")
        else:
            content = path.read_text(encoding="utf-8", errors="replace")

        stat = path.stat()
        return {
            "success": True,
            "filepath": str(path.resolve()),
            "content": content,
            "metadata": {
                "size_bytes": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "extension": extension,
                "num_chars": len(content),
            },
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def list_files(directory: str, extension: str = None) -> list:
    """List files in a directory, optionally filtered by extension."""
    try:
        dir_path = Path(directory)
        if not dir_path.exists():
            return [{"error": f"Directory not found: {directory}"}]
        if not dir_path.is_dir():
            return [{"error": f"Not a directory: {directory}"}]

        if extension is not None:
            if not extension.startswith("."):
                extension = f".{extension}"
            extension = extension.lower()

        results = []
        for item in sorted(dir_path.iterdir()):
            if not item.is_file():
                continue
            if extension and item.suffix.lower() != extension:
                continue
            stat = item.stat()
            results.append({
                "name": item.name,
                "path": str(item.resolve()),
                "size_bytes": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })
        return results
    except Exception as exc:
        return [{"error": str(exc)}]


def write_file(filepath: str, content: str) -> dict:
    """Write text content to a file, creating parent directories if needed."""
    try:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "filepath": str(path.resolve()),
            "bytes_written": path.stat().st_size,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def search_in_file(filepath: str, keyword: str) -> dict:
    """Search for a keyword in a file's content (case-insensitive) and return matches with context."""
    result = read_file(filepath)
    if not result.get("success"):
        return result

    content = result["content"]
    content_lower = content.lower()
    keyword_lower = keyword.lower()
    context_window = 80

    matches = []
    start = 0
    while True:
        pos = content_lower.find(keyword_lower, start)
        if pos == -1:
            break
        ctx_start = max(0, pos - context_window)
        ctx_end = min(len(content), pos + len(keyword) + context_window)
        context = content[ctx_start:ctx_end]
        if ctx_start > 0:
            context = "..." + context
        if ctx_end < len(content):
            context = context + "..."
        matches.append({"position": pos, "context": context})
        start = pos + 1

    return {
        "success": True,
        "filepath": filepath,
        "keyword": keyword,
        "matches_found": len(matches),
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_pdf(path: Path) -> str:
    """Extract text from a PDF file."""
    text_parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def _read_docx(path: Path) -> str:
    """Extract text from a DOCX file."""
    doc = docx.Document(str(path))
    return "\n".join(para.text for para in doc.paragraphs)


# ---------------------------------------------------------------------------
# Tool dispatch map (used by the assistant to call tools by name)
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}

# ---------------------------------------------------------------------------
# Tool Schema — OpenAI function-calling format (adapted per provider in the assistant)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a file and extract its text content. "
                "Supports PDF, DOCX, and plain text files. "
                "Returns the content along with metadata such as file size and modification date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "The path to the file to read.",
                    }
                },
                "required": ["filepath"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List all files in a directory. Optionally filter by file extension. "
                "Returns file names, paths, sizes, and modification dates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "The path to the directory to list.",
                    },
                    "extension": {
                        "type": "string",
                        "description": (
                            "Optional file extension to filter by (e.g. '.pdf', '.txt', '.docx'). "
                            "If omitted, all files are returned."
                        ),
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write text content to a file. Creates parent directories if they don't exist. "
                "Returns the file path and number of bytes written."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "The path where the file should be written.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The text content to write to the file.",
                    },
                },
                "required": ["filepath", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": (
                "Search for a keyword in a file's content (case-insensitive). "
                "Returns all matches with surrounding context text. "
                "Supports PDF, DOCX, and plain text files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "The path to the file to search in.",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "The keyword or phrase to search for (case-insensitive).",
                    },
                },
                "required": ["filepath", "keyword"],
                "additionalProperties": False,
            },
        },
    },
]
