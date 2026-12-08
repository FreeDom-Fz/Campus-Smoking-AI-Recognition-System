# -*- coding: utf-8 -*-
"""
告警台账模块
把吸烟告警从纯文本 event_log.txt 升级为可检索、可导出的结构化台账。

- 存储：outputs/alerts.db（SQLite），永久追加，不自动清理
- 能力：按日期区间、按人员检索；按当前筛选条件导出 Excel
- 兼容：历史 event_log.txt 可一次性迁移入库（幂等，按 ts+image 去重）
"""
import os
import re
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "outputs", "alerts.db")
LOG_PATH = os.path.join(BASE_DIR, "outputs", "event_log.txt")

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    date    TEXT NOT NULL,
    name    TEXT NOT NULL,
    votes   TEXT,
    image   TEXT,
    source  TEXT,
    UNIQUE(ts, image)
);
CREATE INDEX IF NOT EXISTS idx_alerts_date ON alerts(date);
CREATE INDEX IF NOT EXISTS idx_alerts_name ON alerts(name);
"""


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """建库建表，幂等。"""
    with _conn() as conn:
        conn.executescript(_CREATE_SQL)
    return DB_PATH


def add_alert(name, image, votes=None, source="web", ts=None):
    """追加一条告警。ts 缺省取当前时间。返回是否新插入。"""
    ts = ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date = ts[:10]
    sql = "INSERT OR IGNORE INTO alerts (ts, date, name, votes, image, source) VALUES (?,?,?,?,?,?)"
    with _conn() as conn:
        cur = conn.execute(sql, (ts, date, name, votes or "", image or "", source))
        return cur.rowcount > 0


def query(date_from=None, date_to=None, name=None, limit=500, offset=0):
    """按条件检索，返回按时间倒序的字典列表。"""
    sql = "SELECT ts, name, votes, image, source FROM alerts WHERE 1=1"
    args = []
    if date_from:
        sql += " AND date >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND date <= ?"
        args.append(date_to)
    if name:
        sql += " AND name = ?"
        args.append(name)
    sql += " ORDER BY ts DESC LIMIT ? OFFSET ?"
    args.extend([int(limit), int(offset)])
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [
        {"ts": r[0], "date": r[0][:10], "time": r[0][11:], "name": r[1],
         "votes": r[2], "image": r[3], "source": r[4]}
        for r in rows
    ]


def count(date_from=None, date_to=None, name=None):
    sql = "SELECT COUNT(*) FROM alerts WHERE 1=1"
    args = []
    if date_from:
        sql += " AND date >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND date <= ?"
        args.append(date_to)
    if name:
        sql += " AND name = ?"
        args.append(name)
    with _conn() as conn:
        return conn.execute(sql, args).fetchone()[0]


def list_names():
    """返回现存人员名单，用于前端下拉。"""
    with _conn() as conn:
        rows = conn.execute("SELECT name, COUNT(*) FROM alerts GROUP BY name ORDER BY 2 DESC").fetchall()
    return [{"name": r[0], "count": r[1]} for r in rows]


def export_xlsx(out_path, date_from=None, date_to=None, name=None):
    """按筛选条件导出 Excel。"""
    import pandas as pd

    rows = query(date_from=date_from, date_to=date_to, name=name, limit=100000)
    df = pd.DataFrame(rows, columns=["ts", "name", "votes", "image", "source"]) if rows else \
         pd.DataFrame(columns=["ts", "name", "votes", "image", "source"])
    df = df.rename(columns={
        "ts": "告警时间", "name": "人员", "votes": "投票明细",
        "image": "截图文件名", "source": "来源"
    })
    # 时间正序，便于按时间翻阅
    df = df.sort_values("告警时间", ascending=True).reset_index(drop=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="告警台账")
        ws = writer.sheets["告警台账"]
        widths = {"告警时间": 20, "人员": 14, "投票明细": 24, "截图文件名": 34, "来源": 10}
        for col_idx, col_name in enumerate(df.columns, start=1):
            ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = widths.get(col_name, 16)
        ws.freeze_panes = "A2"
    return out_path, len(df)


_PERSON_RE = re.compile(r"人员[:：]\s*([^|]*)")
_VOTE_RE = re.compile(r"投票[:：]\s*(\{.*\})")
_SHOT_RE = re.compile(r"截图[:：]\s*([^|]*)")


def migrate_from_log(log_path=None):
    """解析历史 event_log.txt 入库。幂等，重复执行不会产生重复行。"""
    log_path = log_path or LOG_PATH
    init_db()
    if not os.path.exists(log_path):
        return 0, 0

    inserted = skipped = 0
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m_ts = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\|(.*)$", line)
            if not m_ts:
                skipped += 1
                continue
            ts, rest = m_ts.group(1), m_ts.group(2)
            name_m = _PERSON_RE.search(rest)
            if not name_m:
                skipped += 1
                continue
            name = name_m.group(1).strip() or "未知人员"
            vote_m = _VOTE_RE.search(rest)
            votes = vote_m.group(1).strip() if vote_m else ""
            shot_m = _SHOT_RE.search(rest)
            image = shot_m.group(1).strip() if shot_m else ""
            image = os.path.basename(image.replace("\\", "/"))
            source = "web" if votes else "desktop"
            if add_alert(name=name, image=image, votes=votes, source=source, ts=ts):
                inserted += 1
            else:
                skipped += 1
    return inserted, skipped


if __name__ == "__main__":
    init_db()
    ins, skip = migrate_from_log()
    print(f"迁移完成：新增 {ins} 条，跳过 {skip} 条")
    print(f"库内合计 {count()} 条")
    for n in list_names():
        print(f"  {n['name']}: {n['count']}")
