"""Deployment-database access layer (MySQL/MariaDB on localhost)."""
import os
import mysql.connector
from dotenv import load_dotenv
from pathlib import Path

ROOT = Path(__file__).parent
load_dotenv(ROOT / '.env')

DB_CONFIG = dict(host=os.getenv('DB_HOST', 'localhost'),
                 port=int(os.getenv('DB_PORT', '3306')),
                 user=os.getenv('DB_USER', 'root'),
                 password=os.getenv('DB_PASSWORD', ''),
                 database=os.getenv('DEPLOY_DB', 'student_promotion_deployment'))

_connect_kwargs = dict(charset='utf8mb4', autocommit=False)


def get_conn():
    return mysql.connector.connect(**DB_CONFIG, **_connect_kwargs)


def query(sql, params=None, conn=None):
    own = conn is None
    conn = conn or get_conn()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params or ())
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        if own:
            conn.close()


def execute(sql, params=None, conn=None):
    """Run one statement inside a transaction; returns lastrowid."""
    own = conn is None
    conn = conn or get_conn()
    try:
        cur = conn.cursor()
        cur.execute(sql, params or ())
        lid = cur.lastrowid
        conn.commit()
        cur.close()
        return lid
    except Exception:
        conn.rollback()
        raise
    finally:
        if own:
            conn.close()
