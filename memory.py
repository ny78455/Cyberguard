import sqlite3
import json
import logging
import datetime
from typing import List, Dict, Any, Optional

log = logging.getLogger(__name__)
DB_FILE = "agent_memory.db"

def init_db():
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()

        # Audit Logs
        c.execute('''
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                tool_name TEXT,
                arguments TEXT,
                reasoning TEXT,
                status TEXT,
                result TEXT
            )
        ''')

        # Long Term Memory (KV store or documents)
        c.execute('''
            CREATE TABLE IF NOT EXISTS long_term_memory (
                user_id TEXT,
                key TEXT,
                value TEXT,
                timestamp TEXT,
                PRIMARY KEY (user_id, key)
            )
        ''')

        conn.commit()
        conn.close()
    except Exception as e:
        log.error("Failed to initialize memory database: %s", e)

def log_action(tool_name: str, arguments: dict, reasoning: str, status: str, result: str):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute(
            "INSERT INTO audit_logs (timestamp, tool_name, arguments, reasoning, status, result) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.datetime.utcnow().isoformat() + "Z", tool_name, json.dumps(arguments), reasoning, status, result)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        log.warning("log_action failed: %s", e)

def get_audit_logs(limit: int = 50) -> List[Dict]:
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,))
        rows = c.fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        log.warning("get_audit_logs failed: %s", e)
        return []

def get_memory(user_id: str, key: str) -> Optional[str]:
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT value FROM long_term_memory WHERE user_id = ? AND key = ?", (user_id, key))
        row = c.fetchone()
        conn.close()
        return row[0] if row else None
    except Exception as e:
        log.warning("get_memory failed: %s", e)
        return None

def save_memory(user_id: str, key: str, value: str):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        timestamp = datetime.datetime.utcnow().isoformat() + "Z"
        c.execute(
            "INSERT OR REPLACE INTO long_term_memory (user_id, key, value, timestamp) VALUES (?, ?, ?, ?)",
            (user_id, key, value, timestamp)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        log.warning("save_memory failed: %s", e)
        raise  # Re-raise so the caller knows it failed

# Initialize on load
try:
    init_db()
except Exception as e:
    log.error("Could not initialize agent memory DB: %s", e)
