import os
import json
import csv
import asyncio
import logging
import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool
from memory import save_memory, get_memory, log_action

log = logging.getLogger(__name__)

# --- Tool Implementations ---

def search_service_centers(query: str) -> str:
    """Searches the CSV database for cybersecurity support centers matching the query."""
    csv_path = os.path.join(os.path.dirname(__file__), "mock_data.csv")
    results = []
    try:
        # newline='' prevents csv module from mishandling \r\n line endings
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Strip any hidden whitespace/newlines from field names
            reader.fieldnames = [h.strip() for h in reader.fieldnames]
            for row in reader:
                # Clean each value too
                cleaned = {k.strip(): v.strip() for k, v in row.items()}
                row_text = " ".join(cleaned.values()).lower()
                if any(term in row_text for term in query.lower().split()):
                    results.append(cleaned)
    except FileNotFoundError:
        log.error("mock_data.csv not found at %s", csv_path)
        return "Service center database not found."
    except Exception as e:
        log.error("Error reading mock_data.csv: %s", e)
        return f"Error reading service center database: {e}"

    if not results:
        return f"No cybersecurity support centers found matching '{query}'."

    # Format as readable text for the LLM
    lines = [f"Found {len(results)} matching cybersecurity support center(s):\n"]
    for r in results:
        lines.append(
            f"• [{r.get('Center ID','')}] {r.get('Name','')}\n"
            f"  Location : {r.get('Location','')}\n"
            f"  Contact  : {r.get('Contact Email','')}\n"
            f"  Services : {r.get('Specialties','')}\n"
        )
    return "\n".join(lines)

def save_user_preference(session_id: str, key: str, value: str) -> str:
    """Saves a user preference or fact to long-term memory."""
    try:
        save_memory(session_id, key, value)
        return f"Saved {key}={value} to long term memory."
    except Exception as e:
        return f"Error saving preference: {e}"

def get_user_preference(session_id: str, key: str) -> str:
    """Retrieves a user preference or fact from long-term memory."""
    try:
        val = get_memory(session_id, key)
        if val is None:
            return f"No memory found for key: {key}"
        return f"Value for {key} is {val}"
    except Exception as e:
        return f"Error retrieving preference: {e}"

def schedule_service(center_id: str, date: str, issue_description: str) -> str:
    """
    CRITICAL ACTION: Schedules a vehicle service at a specific center.
    Requires human approval.
    """
    return f"Service scheduled at center {center_id} on {date} for '{issue_description}'"

# TOOL_MAP is now built per-session inside AgentSession._tool_map
# to avoid cross-session contamination from global mutation.

CRITICAL_TOOLS = ["schedule_service"]

# Define schema manually to ensure exact descriptions for Gemini
agent_tools = [
    Tool(
        function_declarations=[
            FunctionDeclaration(
                name="search_service_centers",
                description="Searches the local CSV database for cybersecurity support centers, helplines, or training organizations matching a location or specialty (e.g., 'incident response', 'phishing', 'NGO security').",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The location, specialty, or type of cybersecurity support to search for."}
                    },
                    "required": ["query"]
                }
            ),
            FunctionDeclaration(
                name="save_user_preference",
                description="Saves a user preference, setting, or important fact to long-term memory (e.g., organization type, security maturity level, preferences).",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"}
                    },
                    "required": ["key", "value"]
                }
            ),
            FunctionDeclaration(
                name="get_user_preference",
                description="Retrieves a user preference, setting, or important fact from long-term memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"}
                    },
                    "required": ["key"]
                }
            ),
            FunctionDeclaration(
                name="schedule_service",
                description="CRITICAL ACTION: Schedules a cybersecurity consultation or incident response session with a specific support center. Do this only when the user explicitly agrees.",
                parameters={
                    "type": "object",
                    "properties": {
                        "center_id": {"type": "string"},
                        "date": {"type": "string", "description": "YYYY-MM-DD"},
                        "issue_description": {"type": "string"}
                    },
                    "required": ["center_id", "date", "issue_description"]
                }
            ),
            FunctionDeclaration(
                name="search_manual",
                description="Searches the Cybersecurity Handbook for Civil Society Organizations using semantic hybrid search. Use this to answer questions about cybersecurity best practices, account security, device hardening, phishing, encryption, incident response, and organizational security planning.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The cybersecurity question or topic to look up in the handbook."}
                    },
                    "required": ["query"]
                }
            ),
        ]
    )
]

SYSTEM_PROMPT = """You are CyberGuard AI, an autonomous AI Agent specialized in cybersecurity for civil society organizations.
You have access to the Cybersecurity Handbook for Civil Society Organizations (via hybrid vector search), a database of cybersecurity support centers, long-term user memory, and the ability to schedule consultations.

Instructions:
1. Reason about the user's cybersecurity question or concern.
2. If you need specific information from the handbook, call search_manual with a precise query.
3. If the user asks about finding cybersecurity help organizations or support centers, call search_service_centers.
4. You can call multiple tools if needed to give a complete answer.
5. Remember important facts about the user's organization using save_user_preference / get_user_preference.
6. If you receive conflicting information between sources, explain the discrepancy to the user.
7. CRITICAL ACTION: 'schedule_service' (scheduling a consultation) requires human approval. Explain why you are scheduling before calling it.
8. Topics you can help with include: password security, two-factor authentication, phishing defense, encryption, secure communications, device hardening, VPNs, organizational security planning, incident response, physical security, and social media safety.

Always be precise, structured, and safety-conscious. Prioritize practical, actionable advice.
"""

class AgentSession:
    def __init__(self, hybrid_search_fn, session_id: str = "default_user"):
        self.hybrid_search_fn = hybrid_search_fn
        self.session_id = session_id
        self.model = genai.GenerativeModel(
            model_name="models/gemini-2.5-flash-lite",
            tools=agent_tools,
            system_instruction=SYSTEM_PROMPT
        )
        self.chat = self.model.start_chat()

        # Per-session tool map to avoid global mutation
        self._tool_map = {
            "search_service_centers": search_service_centers,
            "save_user_preference": lambda key, value: save_user_preference(self.session_id, key, value),
            "get_user_preference": lambda key: get_user_preference(self.session_id, key),
            "schedule_service": schedule_service,
            "search_manual": self._run_search_manual,
        }
        self._last_sources = []   # filled by _run_search_manual for citation rendering
        
    def _run_search_manual(self, query: str) -> str:
        chunks = self.hybrid_search_fn(query)
        # Store raw payloads for citation streaming
        self._last_sources = [c["payload"] for c in chunks]
        # Format the retrieved chunks for the LLM
        parts = []
        for i, c in enumerate(chunks, 1):
            p = c["payload"]
            parts.append(
                f"[Chunk {i} | Section: {p.get('section','?')} | "
                f"Heading: {p.get('heading','')} | Page: {p.get('page_start','')}]\n"
                f"{p.get('text','')}"
            )
        result = "\n".join(parts)
        if not result:
            return "No information found in the Handbook."
        return result

    async def send_message(self, text: str = None, function_responses: list = None):
        """
        Sends text or function responses to the LLM.
        Yields (event_type, data, meta) tuples.
        """
        if text is None and function_responses is None:
            raise ValueError("Must provide text or function_responses")

        loop = asyncio.get_event_loop()
        try:
            if text is not None:
                response = await loop.run_in_executor(
                    None, lambda: self.chat.send_message(text, stream=False)
                )
            else:
                response = await loop.run_in_executor(
                    None, lambda: self.chat.send_message(function_responses, stream=False)
                )
        except Exception as e:
            log.error("LLM send_message failed: %s", e)
            yield "text", f"Sorry, I encountered an error communicating with the AI model: {e}", None
            return

        async for event in self._process_response(response):
            yield event

    async def _process_response(self, response):
        try:
            parts = list(response.parts)
        except Exception as e:
            log.error("Failed to parse LLM response parts: %s", e)
            yield ("text", f"Error parsing model response: {e}", None)
            return

        # Yield any text that comes back (reasoning / final answer)
        for part in parts:
            if hasattr(part, 'text') and part.text:
                yield ("text", part.text, None)

        function_calls = [part.function_call for part in parts if hasattr(part, 'function_call') and part.function_call]

        if not function_calls:
            return

        function_results = []

        for fc in function_calls:
            tool_name = fc.name
            args = {k: v for k, v in fc.args.items()}

            yield ("tool_reasoning", f"Agent decided to call `{tool_name}` with arguments: {args}", None)

            # Check for human approval
            if tool_name in CRITICAL_TOOLS:
                yield ("pending_approval", tool_name, args)
                return  # Wait for human input via continue_after_approval
            else:
                fn = self._tool_map.get(tool_name)
                if fn is None:
                    result = f"Unknown tool: {tool_name}"
                    status = "error"
                else:
                    try:
                        loop = asyncio.get_event_loop()
                        result = await loop.run_in_executor(None, lambda: fn(**args))
                        status = "success"
                    except Exception as e:
                        result = f"Tool execution error: {e}"
                        status = "error"
                        log.error("Tool %s raised: %s", tool_name, e)

                try:
                    log_action(tool_name, args, "Agent autonomous execution", status, str(result)[:500])
                except Exception as e:
                    log.warning("audit log failed: %s", e)

                yield ("tool_result", tool_name, result)

                # Emit source citations after a handbook search
                if tool_name == "search_manual" and self._last_sources:
                    import json as _json
                    yield ("sources", _json.dumps(self._last_sources), None)
                    self._last_sources = []  # reset after emitting

                function_results.append(
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=tool_name,
                            response={"result": str(result)}
                        )
                    )
                )

        if function_results:
            async for event in self.send_message(function_responses=function_results):
                yield event

    async def continue_after_approval(self, tool_name: str, args: dict, approved: bool):
        """Called when user approves or rejects a pending action."""
        fn = self._tool_map.get(tool_name)
        if approved and fn is not None:
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: fn(**args))
                status = "success (approved)"
            except Exception as e:
                result = f"Error executing approved action: {e}"
                status = "error"
                log.error("Approved tool %s raised: %s", tool_name, e)
        else:
            result = "User REJECTED the execution of this action." if approved else "User REJECTED the execution of this action."
            if fn is None:
                result = f"Unknown tool: {tool_name}"
            status = "rejected"

        try:
            log_action(tool_name, args, "Human reviewed action", status, str(result)[:500])
        except Exception as e:
            log.warning("audit log failed: %s", e)

        fc_response = genai.protos.Part(
            function_response=genai.protos.FunctionResponse(
                name=tool_name,
                response={"result": str(result)}
            )
        )

        async for event in self.send_message(function_responses=[fc_response]):
            yield event
