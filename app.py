"""
SIH25049 - AI-Driven Public Health Chatbot for Disease Awareness
Prototype backend (Government of Odisha, E&IT Department)

Endpoints:
    GET  /                          -> chat UI (simulates WhatsApp)
    POST /api/chat                  -> {message, session_id, lang} -> bot reply
    POST /whatsapp                  -> Twilio WhatsApp webhook (real WhatsApp messages)
    GET  /api/vaccination-schedule  -> full immunization schedule (static reference data)
    GET  /api/vaccination-centers   -> LIVE nearby vaccination centers, via CoWIN public API
    GET  /api/outbreak-alerts       -> current outbreak alerts (optional ?district=)
    POST /api/admin/push-alert      -> simulate govt health dept. pushing a new alert
    GET  /api/stats                 -> conversation + accuracy stats for the demo

NOTE ON PRODUCTION ARCHITECTURE (see README.md for full detail):
    - This Flask app + nlu.py stand in for a Rasa/Dialogflow NLU server.
    - /api/vaccination-centers pulls LIVE data from CoWIN's public API
      (external_apis.py) — real government data, not a file we wrote.
    - /api/outbreak-alerts stands in for a live feed from the govt.
      Integrated Health Information Platform (IHIP) / IDSP database.
    - The chat UI here stands in for the WhatsApp Business API / Twilio /
      Gupshup webhook that would actually deliver messages on WhatsApp/SMS.
"""
import json
import os
import time
import uuid
from collections import defaultdict

from flask import Flask, jsonify, request, send_from_directory

import ai_engine
import external_apis
from nlu import IntentClassifier, detect_language, FALLBACK_RESPONSES

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

app = Flask(__name__, static_folder="static")
classifier = IntentClassifier()

# In-memory stores (a real deployment would use Postgres/Redis, per the
# "deployable on cloud platforms for scalability" requirement)
SESSIONS = defaultdict(list)          # session_id -> [ {role, text, intent, confidence, ts} ]
CONVERSATIONS = defaultdict(list)     # session_id -> [ {role, content} ] sent to the LLM
ADMIN_TOKEN = "odisha-demo-admin-token"  # demo only - use real auth/secrets in production


def load_json(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


def handle_message(message: str, session_id: str, forced_lang: str = None):
    """Core pipeline shared by the web chat UI (/api/chat) and the WhatsApp
    webhook (/whatsapp): classify, generate a reply (AI or offline fallback),
    log it, and return the record dict. Callers format the response for
    their own channel (JSON vs TwiML)."""
    lang = forced_lang if forced_lang in ("en", "hi", "or") else detect_language(message)
    # Intent is still computed for analytics/the stats dashboard, but no
    # longer decides the reply text — the LLM (Groq/Llama) generates that live below.
    intent, confidence = classifier.classify(message)

    mode = "ai"
    tools_used = []
    if ai_engine.is_configured():
        try:
            history = CONVERSATIONS[session_id]
            reply, tools_used = ai_engine.generate_reply(history, message)
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": reply})
        except Exception:
            mode = "ai_error"
            reply = (
                "The AI service is temporarily unavailable, so here is our offline fallback answer:\n\n"
                + _offline_reply(intent, lang)
            )
    else:
        mode = "offline_fallback"
        reply = _offline_reply(intent, lang)

    record = {
        "session_id": session_id,
        "user_message": message,
        "bot_reply": reply,
        "intent": intent,
        "confidence": round(confidence, 3),
        "lang": lang,
        "mode": mode,
        "tools_used": tools_used,
        "ts": time.time(),
    }
    SESSIONS[session_id].append(record)
    return record


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True) or {}
    message = (body.get("message") or "").strip()
    session_id = body.get("session_id") or str(uuid.uuid4())
    forced_lang = body.get("lang")  # user can pin a language via the UI toggle

    if not message:
        return jsonify({"error": "message is required"}), 400

    record = handle_message(message, session_id, forced_lang)

    return jsonify(
        {
            "reply": record["bot_reply"],
            "intent": record["intent"],
            "confidence": record["confidence"],
            "lang": record["lang"],
            "session_id": session_id,
            "mode": record["mode"],
            "tools_used": record["tools_used"],
        }
    )


@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    """Webhook for Twilio's WhatsApp API. Configure this URL (e.g. via
    ngrok while developing) as the 'WHEN A MESSAGE COMES IN' webhook on
    your Twilio WhatsApp Sandbox / number in the Twilio Console.

    Twilio POSTs form-encoded fields (not JSON) including:
        From = 'whatsapp:+91XXXXXXXXXX'
        Body = the user's message text
    We use the sender's WhatsApp number as the session_id so each person's
    conversation history is tracked independently, same as CONVERSATIONS
    in /api/chat.
    """
    from_number = request.values.get("From", "")
    message = (request.values.get("Body") or "").strip()
    session_id = from_number or str(uuid.uuid4())

    if message:
        record = handle_message(message, session_id)
        reply_text = record["bot_reply"]
    else:
        reply_text = "Please send a text message describing your health question."

    # Twilio expects TwiML (XML) back, not JSON.
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response><Message>" + _xml_escape(reply_text) + "</Message></Response>"
    )
    return app.response_class(twiml, mimetype="text/xml")


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _offline_reply(intent, lang):
    """Fallback used only when GROQ_API_KEY is not set, or the AI call
    errors out, so the prototype still works end-to-end without a key."""
    if intent == "fallback":
        return FALLBACK_RESPONSES.get(lang, FALLBACK_RESPONSES["en"])
    if intent == "vaccination_schedule":
        return _format_vaccination_schedule(lang)
    if intent == "outbreak_alert":
        return _format_outbreak_alerts(lang)
    return classifier.respond(intent, lang) or FALLBACK_RESPONSES.get(lang, FALLBACK_RESPONSES["en"])


def _format_vaccination_schedule(lang):
    schedule = load_json("vaccination_schedule.json")
    headers = {
        "en": "Here is the National Immunization Schedule:",
        "hi": "\u0930\u093e\u0937\u094d\u091f\u094d\u0930\u0940\u092f \u091f\u0940\u0915\u093e\u0915\u0930\u0923 \u0938\u0942\u091a\u0940:",
        "or": "\u091c\u093e\u09a4\u09c0\u09df \u091f\u093f\u0915\u093e\u0915\u09b0\u09a3 \u09b8\u09c2\u091a\u09c0:",
    }
    lines = [headers.get(lang, headers["en"])]
    for entry in schedule:
        lines.append(f"- {entry['age']}: {', '.join(entry['vaccines'])}")
    return "\n".join(lines)


def _format_outbreak_alerts(lang):
    alerts = load_json("outbreak_alerts.json")
    if not alerts:
        no_alert = {
            "en": "No active outbreak alerts at the moment. Stay safe!",
            "hi": "\u0907\u0938 \u0938\u092e\u092f \u0915\u094b\u0908 \u0938\u0915\u094d\u0930\u093f\u092f \u092a\u094d\u0930\u0915\u094b\u092a \u091a\u0947\u0924\u093e\u0935\u0928\u0940 \u0928\u0939\u0940\u0902\u0964",
            "or": "\u0910\u09b8\u09aa\u09be\u0916\u09bf \u0915\u094b\u0928 \u09b8\u0924\u09b0\u094d\u0915\u09a4\u093e \u09a8\u093e\u0939\u09c1\u0901\u0964",
        }
        return no_alert.get(lang, no_alert["en"])

    header = {
        "en": "Active outbreak alerts:",
        "hi": "\u0938\u0915\u094d\u0930\u093f\u092f \u092a\u094d\u0930\u0915\u094b\u092a \u091a\u0947\u0924\u093e\u0935\u0928\u093f\u092f\u093e\u0902:",
        "or": "\u09b8\u0915\u094d\u0930\u09bf\u09df \u09b8\u09a4\u09b0\u094d\u0915\u09a4\u093e:",
    }
    lines = [header.get(lang, header["en"])]
    for a in alerts:
        lines.append(f"- [{a['severity']}] {a['disease']} in {a['district']} ({a['issued_on']}): {a['message']}")
    return "\n".join(lines)


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"ai_configured": ai_engine.is_configured(), "model": ai_engine.MODEL})


@app.route("/api/vaccination-schedule", methods=["GET"])
def vaccination_schedule():
    return jsonify(load_json("vaccination_schedule.json"))


@app.route("/api/vaccination-centers", methods=["GET"])
def vaccination_centers():
    """LIVE vaccination center lookup — pulls real, current data from
    CoWIN's public API by pincode (no API key needed). This is genuinely
    external, changing data, unlike vaccination_schedule.json above (which
    is static reference info about *which* vaccine is due at what age).

    Usage: GET /api/vaccination-centers?pincode=751001
    Falls back to a clear "unavailable" response (not fabricated data) if
    CoWIN can't be reached — e.g. outside India, or the demo network
    blocks it — rather than pretending to have live data we don't.
    """
    pincode = request.args.get("pincode", "").strip()
    if not pincode:
        return jsonify({"error": "pincode query param is required, e.g. ?pincode=751001"}), 400

    centers = external_apis.get_vaccination_centers_by_pincode(pincode)
    if centers is None:
        return jsonify({
            "source": "CoWIN public API",
            "live": False,
            "error": "Could not reach CoWIN right now (network, rate limit, or the pincode is outside India). Try again shortly.",
        }), 502

    return jsonify({"source": "CoWIN public API", "live": True, "pincode": pincode, "centers": centers})


@app.route("/api/outbreak-alerts", methods=["GET"])
def outbreak_alerts():
    alerts = load_json("outbreak_alerts.json")
    district = request.args.get("district")
    if district:
        alerts = [a for a in alerts if a["district"].lower() == district.lower()]
    return jsonify(alerts)


@app.route("/api/admin/push-alert", methods=["POST"])
def push_alert():
    """Simulates the govt. health database pushing a new real-time outbreak
    alert into the system (e.g. from IHIP/IDSP)."""
    token = request.headers.get("X-Admin-Token")
    if token != ADMIN_TOKEN:
        return jsonify({"error": "unauthorized"}), 401

    body = request.get_json(force=True) or {}
    required = ["district", "disease", "severity", "message"]
    if not all(k in body for k in required):
        return jsonify({"error": f"missing fields, need {required}"}), 400

    alerts = load_json("outbreak_alerts.json")
    new_alert = {
        "id": (max([a["id"] for a in alerts], default=0) + 1),
        "district": body["district"],
        "disease": body["disease"],
        "severity": body["severity"],
        "message": body["message"],
        "issued_on": time.strftime("%Y-%m-%d"),
        "source": body.get("source", "Manual Admin Push - Simulated"),
    }
    alerts.append(new_alert)
    with open(os.path.join(DATA_DIR, "outbreak_alerts.json"), "w", encoding="utf-8") as f:
        json.dump(alerts, f, ensure_ascii=False, indent=2)

    return jsonify({"status": "ok", "alert": new_alert}), 201


@app.route("/api/stats", methods=["GET"])
def stats():
    """Basic usage stats used on the demo dashboard, standing in for the
    'reaching 80% accuracy' / 'increasing awareness by 20%' KPIs."""
    total_messages = sum(len(v) for v in SESSIONS.values())
    intents_hit = defaultdict(int)
    fallback_count = 0
    for records in SESSIONS.values():
        for r in records:
            intents_hit[r["intent"]] += 1
            if r["intent"] == "fallback":
                fallback_count += 1

    resolved_rate = 0.0
    if total_messages:
        resolved_rate = round(100 * (total_messages - fallback_count) / total_messages, 1)

    return jsonify(
        {
            "total_sessions": len(SESSIONS),
            "total_messages": total_messages,
            "resolved_rate_percent": resolved_rate,
            "intent_breakdown": intents_hit,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
