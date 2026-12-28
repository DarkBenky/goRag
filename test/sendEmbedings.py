import json
import sqlite3
import struct
import sys
import urllib.request
import time

import sqlite_vec

DB_PATH = "/media/user/2TB Clear/codeDB/db.db.bak"
SERVER_URL = "http://localhost:8087/api/add"


def iterEmbeddings(dbPath: str = DB_PATH):
    """Yield (code, lang, hash, embedding) tuples from the database.

    The embeddings live in the sqlite-vec virtual table vec_items, keyed by
    the same rowid as items. The raw bytes are float32 little-endian.
    """
    conn = sqlite3.connect(dbPath)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)

    cursor = conn.execute(
        "SELECT i.code, i.lang, i.hash, v.embedding "
        "FROM items i JOIN vec_items v ON i.rowid = v.rowid"
    )

    for code, lang, hash_val, emb in cursor:
        embedding = struct.unpack(f"{len(emb) // 4}f", emb)
        yield code, lang, hash_val, embedding

    conn.close()


def postEmbedding(code: str, lang: str, hash_val: str, embedding, serverUrl: str = SERVER_URL):
    """POST one embedding to the go server's /api/add endpoint."""
    payload = json.dumps({
        "hash": hash_val,
        "text": code,
        "metadata": json.dumps({"lang": lang}),
        "embedding": embedding,
    }).encode()

    req = urllib.request.Request(
        serverUrl,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return resp.status


if __name__ == "__main__":
    if "--stats" in sys.argv:
        from viewStats import serve
        serve()
        raise SystemExit

    added = 0
    maxFailCount = 5
    failedCount = 0
    start = time.time()
    for code, lang, hash_val, embedding in iterEmbeddings():
        failed = False
        try:
            status = postEmbedding(code, lang, hash_val, embedding)
            print(f"Posted {hash_val} ({lang}) -> HTTP {status}")
            if status != 200:
                print(f"Fail: {status}")
                failed = True
            else:
                maxFailCount = 5
                added += 1
                if added % 128 == 0:
                    print("\nRate:", added / (time.time() - start), " tps\n")
        except Exception as e:
            print(f"Failed to post {hash_val} ({lang}): {e}")
            failed = True

        if failed:
            failedCount += 1
            maxFailCount -= 1
            if maxFailCount <= 0:
                print("Too many failures, aborting")
                print("="*24)
                print(f"Added {added} embeddings")
                print(f"Failed to add {failedCount} embeddings")
                break
    