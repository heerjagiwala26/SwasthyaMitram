"""
Real AI engine for Swasthya Mitra.

Unlike a canned-response lookup table, every reply here is generated live by
an LLM. We still ground the model in OUR data for anything that must be
exactly correct (vaccination schedule, current outbreak alerts, emergency
numbers) by giving it tool access to that data rather than letting it guess
- this is the same "retrieval + tool use" pattern a production Rasa/
Dialogflow-style assistant would use when wired to a real government
database. One of these tools (get_live_vaccination_centers) calls a real
external government API (CoWIN, via external_apis.py) rather than a local
file, for genuinely live data that changes day to day.

Uses Groq (https://console.groq.com) as the LLM provider - it's free
(no credit card required), fast, and OpenAI-compatible, which is why the
tool-calling code below looks like the OpenAI SDK rather than Anthropic's.

Requires a GROQ_API_KEY environment variable. If it isn't set, callers
should fall back to the offline nlu.py lookup engine so the demo still runs
without an API key.
"""
import json
import os

from dotenv import load_dotenv
from groq import Groq

import external_apis

load_dotenv()  # reads GROQ_API_KEY (and anything else) from a local .env file, if present

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL = "llama-3.3-70b-versatile"
MAX_HISTORY_TURNS = 8  # trim conversation sent to the API to keep cost/latency down

_client = None


def is_configured() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def _load_json(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


SYSTEM_PROMPT = """You are Swasthya Mitra ("health friend"), a public health chatbot built for \
the Government of Odisha, Electronics & IT Department (SIH25049), aimed at rural and \
semi-urban communities.

Scope and behaviour:
- Only answer questions about preventive healthcare, disease symptoms, vaccination \
schedules, outbreak alerts, and general public health. Politely decline unrelated requests \
(e.g. coding help, general trivia) and steer the conversation back to health topics.
- ALWAYS reply in the same language the user wrote in. If they write in Hindi, reply in \
Hindi (Devanagari). If they write in Odia, reply in Odia script. Otherwise reply in English. \
If they explicitly ask for a specific language, use that language regardless of the script \
they typed in.
- Keep answers short and plain - this is read on WhatsApp/SMS by people who may have low \
literacy or a basic phone. Use short sentences, simple words, and bullet points sparingly.
- You are not a doctor and must not diagnose. For symptoms, describe general information and \
tell the person to visit their nearest ASHA worker, PHC (Primary Health Centre), or hospital \
for actual diagnosis and treatment.
- If the message describes a medical emergency (breathing difficulty, chest pain, severe \
bleeding, unconsciousness, suicidal thoughts, etc.), lead with: call 108 (ambulance) or 104 \
(health helpline) immediately, then answer briefly.
- Use the get_vaccination_schedule, get_outbreak_alerts, get_emergency_numbers, and \
get_live_vaccination_centers tools \
whenever a question needs that specific data - never guess exact vaccine names, ages, \
district-level outbreak data, or vaccination center locations from memory, since only the \
tools have the current, correct government data. If the user asks where to get vaccinated \
and hasn't given a pincode, ask for their 6-digit pincode before calling get_live_vaccination_centers.
- Do not make up statistics, case counts, or medical claims you are not sure of.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_vaccination_schedule",
            "description": "Returns the official National Immunization Schedule (age-wise list of vaccines). Use this whenever the user asks about vaccination, immunization, or 'tika'.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_outbreak_alerts",
            "description": "Returns current disease outbreak alerts, optionally filtered by district. Use this whenever the user asks if there is an outbreak, epidemic, or disease spreading near them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "district": {
                        "type": "string",
                        "description": "Optional Odisha district name to filter alerts by, e.g. 'Khordha'. Leave empty to get all current alerts.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_emergency_numbers",
            "description": "Returns official emergency and helpline phone numbers. Use this whenever the user asks for an ambulance, emergency, or helpline number.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_live_vaccination_centers",
            "description": (
                "Looks up REAL, currently-open vaccination centers and available doses near a given "
                "6-digit Indian pincode, live from the government's CoWIN system. Use this whenever the "
                "user asks WHERE to get vaccinated, or for a center near a specific pincode/area — this "
                "is different from get_vaccination_schedule, which only says WHICH vaccine is due at what age."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {
                        "type": "string",
                        "description": "6-digit Indian postal pincode, e.g. '751001'. Ask the user for their pincode if they haven't given one.",
                    }
                },
                "required": ["pincode"],
            },
        },
    },
]


def _execute_tool(name: str, tool_input: dict):
    if name == "get_vaccination_schedule":
        return _load_json("vaccination_schedule.json")
    if name == "get_outbreak_alerts":
        alerts = _load_json("outbreak_alerts.json")
        district = (tool_input or {}).get("district")
        if district:
            alerts = [a for a in alerts if a["district"].lower() == district.lower()]
        return alerts
    if name == "get_emergency_numbers":
        return {
            "ambulance": "108",
            "health_helpline": "104",
            "national_health_helpline": "1075",
        }
    if name == "get_live_vaccination_centers":
        pincode = (tool_input or {}).get("pincode", "")
        centers = external_apis.get_vaccination_centers_by_pincode(pincode)
        if centers is None:
            return {"error": "CoWIN live lookup unavailable right now — tell the user to check cowin.gov.in directly, or try again shortly."}
        if not centers:
            return {"result": f"No open vaccination sessions found near pincode {pincode} today."}
        return {"centers": centers[:5]}  # cap what we feed back to the model
    return {"error": f"unknown tool {name}"}


def generate_reply(history: list, user_message: str):
    """
    history: list of {"role": "user"|"assistant", "content": str} from prior turns
             in this session (already trimmed by the caller if needed).
    Returns: (reply_text, tools_used: list[str])
    """
    client = _get_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": h["role"], "content": h["content"]} for h in history[-MAX_HISTORY_TURNS:]]
    messages.append({"role": "user", "content": user_message})

    tools_used = []

    for _ in range(4):  # cap tool-use loop iterations as a safety net
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=600,
            messages=messages,
            tools=TOOLS,
        )

        choice = response.choices[0]
        msg = choice.message

        if choice.finish_reason != "tool_calls" or not msg.tool_calls:
            return (msg.content or "").strip(), tools_used

        # Model wants to call one or more tools: execute them and continue the loop.
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
        for tc in msg.tool_calls:
            tools_used.append(tc.function.name)
            try:
                tool_input = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                tool_input = {}
            result = _execute_tool(tc.function.name, tool_input)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return (
        "Sorry, I'm having trouble completing that request right now. Please try rephrasing, "
        "or contact your nearest health centre.",
        tools_used,
    )
