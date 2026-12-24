"""Search corpus-derived matter notes and resolve their numbered sources to raw file paths."""
import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from engram_repro.env.evidence import STOP_WORDS, WORD


def build(notes, db):
    records = [json.loads(line) for line in notes.read_text().splitlines()]
    matters = {r['matter'] for r in records}
    if len(records) != 266 or len(matters) != 266:
        raise ValueError("Expected one corpus note for every matter")
    tmp = db.with_suffix('.building')
    with closing(sqlite3.connect(tmp)) as conn, conn:
        conn.execute("CREATE VIRTUAL TABLE notes USING fts5(matter UNINDEXED, fact, paths, profile, tokenize='porter unicode61')")
        for record in records:
            lines = [line.strip(' |-*') for line in record['note'].splitlines() if line.strip(' |-*')]
            profile = ' '.join(lines[:4])[:300]
            for line in lines:
                numbers = re.findall(r'\[([\d,;\s]+)\]', line)
                indices = [int(i) for group in numbers for i in re.findall(r'\d+',group)]
                paths = dict.fromkeys(record['paths'][i-1] for i in indices if 0 < i <= len(record['paths']))
                if len(line) > 20:
                    conn.execute("INSERT INTO notes VALUES (?,?,?,?)", (record['matter'],line,'\n'.join(paths),profile))
            for path in record['paths']:
                conn.execute("INSERT INTO notes VALUES (?,?,?,?)",(record['matter'],Path(path).stem.replace('-',' '),path,profile))
    tmp.replace(db)


def search(db, query):
    words = WORD.findall(query.lower())
    terms = list(dict.fromkeys(w for w in words if len(w)>2 and w not in STOP_WORDS))[:24]
    if not terms:
        return ''
    pairs = [a+' '+b for a,b in zip(words,words[1:]) if a in terms and b in terms][:16]
    match = ' OR '.join(f'"{t}"' for t in terms+pairs)
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
        rows = conn.execute('SELECT matter,fact,paths FROM notes WHERE notes MATCH ? ORDER BY bm25(notes,0,2,1,0.3) LIMIT 180',(match,)).fetchall()
    grouped = {}
    for matter,fact,paths in rows:
        if matter not in grouped and len(grouped)>=10:
            continue
        claims=grouped.setdefault(matter,[])
        if len(claims)<2:
            claims.append(re.sub(r'\[[\d,;\s]+\]','',fact)[:380]+' '+' '.join(paths.splitlines()[:2]))
    return '\n'.join(f"{matter}: "+' | '.join(facts) for matter,facts in grouped.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('notes',type=Path)
    parser.add_argument('db',type=Path)
    args=parser.parse_args()
    build(args.notes,args.db)
