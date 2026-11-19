"""Shared helpers for intent classification: normalization, template groups."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
LABELS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]

PREFIXES = ["ban oi", "cho minh hoi", "cho toi hoi", "xin hoi"]
# In-scope object phrases (longest first) -> replaced by OBJ to build template skeletons.
OBJECTS = sorted([
    "chai nuoc", "chai nhua", "binh nuoc", "chai",
    "coc uong nuoc", "coc", "tach", "ly",
    "dien thoai di dong", "dien thoai", "smartphone",
    "cuon sach", "quyen sach", "sach",
    "chuot may tinh", "chuot",
    "hop giay", "thung giay", "hop",
    "xe oto do choi", "xe o to do choi", "oto do choi", "o to do choi", "xe do choi",
], key=len, reverse=True)
CLASSIFIERS = ["cai", "chiec", "con", "cuon", "quyen"]


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def skeleton(s: str) -> str:
    s = normalize(s)
    for p in PREFIXES:
        if s.startswith(p + " "):
            s = s[len(p) + 1:]
            break
    for o in OBJECTS:
        s = re.sub(rf"\b{o}\b", "OBJ", s)
    s = re.sub(rf"\b({'|'.join(CLASSIFIERS)}) OBJ\b", "OBJ", s)
    return s


OBJ_SPAN = re.compile(
    rf"\b(?:(?:{'|'.join(CLASSIFIERS)}) )?(?:{'|'.join(OBJECTS)})\b"
)
STOP = {"nao", "trong", "tren", "thay", "khong", "mua", "them", "mot", "chiec", "coc"}


def harvest_oos_nouns(tr):
    """Extract out-of-scope noun phrases from train OOS sentences that reuse an
    in-scope template (e.g. 'co bao nhieu <den ban> trong hinh anh')."""
    tmpl = set(tr[tr.intent.isin(["COUNT", "EXIST", "LOCATION"])].group)
    pats = [re.compile("^" + re.escape(t).replace("OBJ", "([a-z ]+?)") + "$")
            for t in tmpl if t.count("OBJ") == 1]
    nouns = set()
    for s in tr[tr.intent == "OUT_OF_SCOPE"].text:
        for p0 in PREFIXES:
            if s.startswith(p0 + " "):
                s = s[len(p0) + 1:]
                break
        for p in pats:
            m = p.match(s)
            if m:
                w = m.group(1).split()
                if 1 <= len(w) <= 4 and not STOP & set(w):
                    nouns.add(" ".join(w))
                break
    return sorted(nouns)


def augment(tr, seed=0, n_oos=1200, n_syn=1):
    """Return extra training rows (text, y):
    - in-scope COUNT/EXIST/LOCATION sentences with the object swapped for an
      out-of-scope noun -> OUT_OF_SCOPE
    - same sentences with the object swapped for another in-scope synonym (label kept)."""
    import random
    rng = random.Random(seed)
    oos_nouns = harvest_oos_nouns(tr)
    ins = tr[tr.intent.isin(["COUNT", "EXIST", "LOCATION"])]
    ins = ins[ins.text.str.contains(OBJ_SPAN)]
    rows = []
    for t in ins.sample(n=min(n_oos, len(ins)), random_state=seed).text:
        rows.append((OBJ_SPAN.sub(rng.choice(oos_nouns), t, count=1), LABELS.index("OUT_OF_SCOPE")))
    for t, y in zip(ins.text, ins.y):
        for _ in range(n_syn):
            rows.append((OBJ_SPAN.sub(rng.choice(OBJECTS), t, count=1), y))
    return pd.DataFrame(rows, columns=["text", "y"]), oos_nouns


def load():
    tr = pd.read_csv(DATA / "intent_train.csv")
    te = pd.read_csv(DATA / "intent_test.csv")
    tr["text"] = tr.question.map(normalize)
    te["text"] = te.question.map(normalize)
    tr["y"] = tr.intent.map(LABELS.index)
    tr["group"] = tr.question.map(skeleton)
    return tr, te
