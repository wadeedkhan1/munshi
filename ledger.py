"""Munshi demo app: type Roman-Urdu messages, the local fine-tuned model extracts the entry,
and the code (not the model) keeps the ledger and balances in SQLite.

Usage: python ledger.py --model munshi
Commands: type a message, or "hisaab" (balances), "list" (all entries), "exit".
"""

import argparse
import json
import sqlite3

from evaluate import ask, parse

SYSTEM = open("system_prompt.txt", encoding="utf-8").read().strip()


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS entries (
        id INTEGER PRIMARY KEY, ts TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT,
        type TEXT, party TEXT, item TEXT, qty REAL, unit TEXT, amount REAL)""")


def balances(db):
    # udhaar adds to what a customer owes; payment reduces it
    q = """SELECT party,
             SUM(CASE WHEN type='udhaar' THEN COALESCE(amount,0) ELSE 0 END)
           - SUM(CASE WHEN type='payment' THEN COALESCE(amount,0) ELSE 0 END) AS owes
           FROM entries WHERE party IS NOT NULL AND type IN ('udhaar','payment')
           GROUP BY party ORDER BY owes DESC"""
    for party, owes in db.execute(q):
        print(f"  {party:<18} Rs {owes:,.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="munshi")
    ap.add_argument("--db", default="ledger.db")
    ap.add_argument("--host", default="http://localhost:11434")
    args = ap.parse_args()
    db = sqlite3.connect(args.db)
    setup(db)

    print("Munshi - dukan ka hisaab. Type a message, 'hisaab', 'list' or 'exit'.")
    while True:
        msg = input("> ").strip()
        if msg in ("exit", "quit"):
            break
        if msg == "hisaab":
            balances(db)
            continue
        if msg == "list":
            for row in db.execute("SELECT ts, type, party, item, qty, unit, amount FROM entries"):
                print(" ", row)
            continue
        entry = parse(ask(args.model, [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": msg}], args.host))
        if not entry or entry.get("type") not in {"udhaar", "payment", "sale", "purchase", "expense"}:
            print("  Samajh nahi aaya, dobara likhein.")
            continue
        print("  " + json.dumps(entry, ensure_ascii=False))
        if input("  Save? (y/n) ").strip().lower() == "y":
            db.execute("INSERT INTO entries (message,type,party,item,qty,unit,amount) VALUES (?,?,?,?,?,?,?)",
                       (msg, entry["type"], entry.get("party"), entry.get("item"), entry.get("qty"),
                        entry.get("unit"), entry.get("amount")))
            db.commit()


if __name__ == "__main__":
    main()
