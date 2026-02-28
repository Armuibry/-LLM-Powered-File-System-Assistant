#!/usr/bin/env python3
"""
llm_file_assistant.py — LLM-powered file system assistant with multi-provider support.

Integrates the file system tools from fs_tools.py with OpenAI, Anthropic, or Google
LLMs via their native function-calling / tool-use APIs.

Usage:
    python llm_file_assistant.py                          # defaults from .env
    python llm_file_assistant.py --provider openai --model gpt-4o-mini
    python llm_file_assistant.py --provider anthropic --model claude-sonnet-4-20250514
    python llm_file_assistant.py --provider google --model gemini-2.0-flash
    python llm_file_assistant.py --provider groq --model llama-3.3-70b-versatile  # default
    python llm_file_assistant.py --provider groq --model llama-3.1-8b-instant
"""

import argparse
import json
import os

from dotenv import load_dotenv

from fs_tools import TOOL_FUNCTIONS, TOOLS_SCHEMA

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful file system assistant. You help users manage and analyze "
    "resume files stored on disk. You can read files (PDF, DOCX, TXT), list "
    "directory contents, write files, and search for keywords within files.\n\n"
    "IMPORTANT: The resumes are stored in the 'resumes' directory (relative path). "
    "Always use 'resumes' as the directory path, and 'resumes/<filename>' for file paths. "
    "When you need to find resumes, ALWAYS start by calling list_files with directory='resumes' "
    "to discover the actual file names — do NOT guess file names.\n\n"
    "When the user asks about resumes, use the available tools to fulfill their "
    "request. For example:\n"
    "- To read a resume, use the read_file tool.\n"
    "- To list resumes in a folder, use the list_files tool with directory='resumes'.\n"
    "- To find resumes mentioning a skill, first list_files to get file names, then search_in_file on each.\n"
    "- To create a summary file, read the resume first, then use write_file.\n\n"
    "Always provide clear, helpful responses based on the tool results."
)

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "google": "gemini-2.0-flash",
    "groq": "openai/gpt-oss-20b",
}


# ---------------------------------------------------------------------------
# Provider-specific adapters
# ---------------------------------------------------------------------------

def _openai_tools_format(schema: list) -> list:
    """OpenAI uses TOOLS_SCHEMA as-is (it's already in their format)."""
    return schema


def _anthropic_tools_format(schema: list) -> list:
    """Anthropic uses {name, description, input_schema} — unwrap from OpenAI's envelope."""
    tools = []
    for tool in schema:
        fn = tool["function"]
        tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "input_schema": fn["parameters"],
        })
    return tools


def _google_tools_format(schema: list) -> list:
    """Google GenAI uses a list of function declarations."""
    declarations = []
    for tool in schema:
        fn = tool["function"]
        declarations.append({
            "name": fn["name"],
            "description": fn["description"],
            "parameters": fn["parameters"],
        })
    return declarations


# ---------------------------------------------------------------------------
# Dispatch: call the actual fs_tools function by name
# ---------------------------------------------------------------------------

def dispatch_tool_call(name: str, arguments: dict) -> str:
    """Execute a tool function and return its result as a JSON string."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    result = func(**arguments)
    return json.dumps(result, default=str)


# ---------------------------------------------------------------------------
# LLMFileAssistant class
# ---------------------------------------------------------------------------

class LLMFileAssistant:
    """Multi-provider LLM assistant with file system tool calling."""

    def __init__(self, provider: str = "openai", model: str = None, api_key: str = None):
        self.provider = provider.lower()
        self.model = model or DEFAULT_MODELS.get(self.provider, "gpt-4o-mini")
        self.messages = []

        if self.provider == "openai":
            self._init_openai(api_key)
        elif self.provider == "groq":
            self._init_groq(api_key)
        elif self.provider == "anthropic":
            self._init_anthropic(api_key)
        elif self.provider == "google":
            self._init_google(api_key)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}. Use 'openai', 'anthropic', 'google', or 'groq'.")

    # -- Initializers -------------------------------------------------------

    def _init_openai(self, api_key: str = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.tools = _openai_tools_format(TOOLS_SCHEMA)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _init_groq(self, api_key: str = None):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.tools = _openai_tools_format(TOOLS_SCHEMA)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _init_anthropic(self, api_key: str = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.tools = _anthropic_tools_format(TOOLS_SCHEMA)
        self.messages = []

    def _init_google(self, api_key: str = None):
        from google import genai
        self.genai = genai
        self.client = genai.Client(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
        self.tools = _google_tools_format(TOOLS_SCHEMA)
        self.messages = []

    # -- Main chat method ---------------------------------------------------

    def chat(self, user_message: str) -> str:
        """Send a message and handle the tool-calling loop until a final text answer."""
        if self.provider in ("openai", "groq"):
            return self._chat_openai(user_message)
        elif self.provider == "anthropic":
            return self._chat_anthropic(user_message)
        elif self.provider == "google":
            return self._chat_google(user_message)

    # -- OpenAI -------------------------------------------------------------

    def _chat_openai(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})

        extra_kwargs = {}
        if self.provider == "groq":
            extra_kwargs["parallel_tool_calls"] = False

        max_retries = 2
        retries = 0

        while True:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tools,
                **extra_kwargs,
            )
            choice = response.choices[0]
            message = choice.message

            if message.tool_calls:
                assistant_msg = {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                }
                self.messages.append(assistant_msg)
                for tool_call in message.tool_calls:
                    name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    print(f"  [tool] {name}({args})")
                    result = dispatch_tool_call(name, args)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                text = message.content or ""
                self.messages.append({"role": "assistant", "content": text})
                return text

    # -- Anthropic ----------------------------------------------------------

    def _chat_anthropic(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})

        while True:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=self.tools,
                messages=self.messages,
            )

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            text_blocks = [b for b in response.content if b.type == "text"]

            if tool_use_blocks:
                self.messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for block in tool_use_blocks:
                    name = block.name
                    args = block.input
                    print(f"  [tool] {name}({args})")
                    result = dispatch_tool_call(name, args)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
                self.messages.append({"role": "user", "content": tool_results})

                if response.stop_reason == "end_turn":
                    text = " ".join(b.text for b in text_blocks) if text_blocks else ""
                    if text:
                        return text
            else:
                text = " ".join(b.text for b in text_blocks) if text_blocks else ""
                self.messages.append({"role": "assistant", "content": response.content})
                return text

    # -- Google GenAI -------------------------------------------------------

    def _chat_google(self, user_message: str) -> str:
        from google.genai import types

        tools = [types.Tool(function_declarations=self.tools)]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=tools,
        )

        self.messages.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        while True:
            response = self.client.models.generate_content(
                model=self.model,
                contents=self.messages,
                config=config,
            )

            candidate = response.candidates[0]
            parts = candidate.content.parts
            self.messages.append(candidate.content)

            function_calls = [p for p in parts if p.function_call]

            if function_calls:
                function_responses = []
                for part in function_calls:
                    fc = part.function_call
                    name = fc.name
                    args = dict(fc.args) if fc.args else {}
                    print(f"  [tool] {name}({args})")
                    result_str = dispatch_tool_call(name, args)
                    result_dict = json.loads(result_str)
                    function_responses.append(
                        types.Part.from_function_response(name=name, response=result_dict)
                    )
                self.messages.append(types.Content(role="user", parts=function_responses))
            else:
                text_parts = [p.text for p in parts if p.text]
                return " ".join(text_parts) if text_parts else ""


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="LLM-Powered File System Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python llm_file_assistant.py --provider openai --model gpt-4o-mini\n"
            "  python llm_file_assistant.py --provider anthropic\n"
            "  python llm_file_assistant.py --provider google --model gemini-2.0-flash\n"
        ),
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic", "google", "groq"],
        default=os.getenv("LLM_PROVIDER", "openai"),
        help="LLM provider (default: from LLM_PROVIDER env var, or 'openai')",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL"),
        help="Model name (default: provider-specific default)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: from environment variable)",
    )
    args = parser.parse_args()

    print(f"LLM File System Assistant")
    print(f"Provider: {args.provider} | Model: {args.model or DEFAULT_MODELS[args.provider]}")
    print(f"Type 'quit' or 'exit' to stop.\n")

    assistant = LLMFileAssistant(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
    )

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        try:
            response = assistant.chat(user_input)
            print(f"\nAssistant: {response}\n")
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
