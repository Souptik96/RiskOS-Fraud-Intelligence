import sqlite3
import hashlib
import pandas as pd
from typing import Optional

class DatabaseManager:
    def __init__(self, db_path=":memory:"):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            transaction_id TEXT,
            timestamp TEXT,
            amount REAL,
            description TEXT,
            merchant TEXT,
            category TEXT,
            is_flagged INTEGER DEFAULT 0,
            risk_score REAL DEFAULT 0.0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        conn.commit()
        conn.close()

    def create_user(self, username: str, password: str, email: str = None) -> bool:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            pwd_hash = hashlib.sha256(password.encode()).hexdigest()
            cur.execute("INSERT INTO users (username, password_hash, email) VALUES (?, ?, ?)", (username, pwd_hash, email))
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            return False

    def authenticate_user(self, username: str, password: str) -> Optional[int]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        pwd_hash = hashlib.sha256(password.encode()).hexdigest()
        cur.execute("SELECT id FROM users WHERE username = ? AND password_hash = ?", (username, pwd_hash))
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None

    def store_transactions(self, user_id: int, df: pd.DataFrame):
        conn = sqlite3.connect(self.db_path)
        df = df.copy()
        df['user_id'] = user_id
        df.to_sql('transactions', conn, if_exists='append', index=False)
        conn.close()

    def get_transactions(self, user_id: int, days: int = 30):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM transactions WHERE user_id = ? ORDER BY timestamp DESC", (user_id,))
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
        conn.close()
        import pandas as pd
        return pd.DataFrame(rows, columns=cols)
