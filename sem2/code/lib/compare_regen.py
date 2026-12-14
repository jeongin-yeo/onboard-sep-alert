"""Classify how regenerated result files differ from the committed ones (git diff in, CSV of path / kind / detail out).

다시 만든 결과와 저장소 커밋 비교. Usage (from sem2/): python code/lib/compare_regen.py [출력 CSV]

`git diff --name-only`(줄 끝만 다른 파일은 빠짐)로 바뀐 추적 파일을 모아, 파일마다 무엇이 달라졌는지 나눈다:
  order       줄 집합은 같고 순서만 다름
  provenance  JSON 에서 만든 시각·git·실행 환경 기록 키만, 또는 CSV 에서 같은 이름의 열(실행 시간 seconds 등)만 다름
  content     그 밖의 내용이 다름(줄 수·바뀐 줄 수를 적음)
  binary      글자 파일이 아님(sha256 만 다름)
  missing     커밋에는 있는데 작업 폴더에 없음(어느 단계가 지우고 다시 만들지 않음)
출력: CSV(path, kind, detail). 기본 results/reproduce_logs/compare_regen.csv
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ACTA = Path(__file__).resolve().parents[2]
PROV_KEYS = {"created_utc", "started_utc", "finished_utc", "fetched_utc", "frozen_utc", "received_utc", "git", "commit",
             "dirty", "host", "hostname", "python", "platform", "elapsed_s", "seconds", "runtime_s", "minutes", "command", "argv", "cwd"}


def git(*a: str, text: bool = True):
    return subprocess.run(["git", *a], cwd=ACTA, capture_output=True, text=text, check=True).stdout


def strip_prov(o):
    if isinstance(o, dict):
        return {k: strip_prov(v) for k, v in o.items() if k not in PROV_KEYS}
    if isinstance(o, list):
        return [strip_prov(v) for v in o]
    return o


def lines(b: bytes) -> list[str]:
    return b.decode("utf-8").replace("\r\n", "\n").rstrip("\n").split("\n")


def csv_without_prov(ls: list[str]) -> tuple[list[str], list[tuple[str, ...]], list[str]]:
    """(머리 줄, 출처 기록 열을 뺀 행 정렬, 뺀 열 이름)."""
    rows = list(csv.reader(ls))
    if not rows:
        return [], [], []
    head = rows[0]
    keep = [i for i, h in enumerate(head) if h not in PROV_KEYS]
    return head, sorted(tuple(r[i] if i < len(r) else "" for i in keep) for r in rows[1:]), [h for h in head if h in PROV_KEYS]


def classify(rel: str) -> tuple[str, str]:
    if not (ACTA / rel).exists():
        return "missing", "deleted in the working tree"
    new = (ACTA / rel).read_bytes()
    old = git("show", f"HEAD:./{rel}", text=False)
    try:
        a, b = lines(old), lines(new)
    except UnicodeDecodeError:
        return "binary", f"{len(old)} -> {len(new)} bytes"
    if sorted(a) == sorted(b):
        return "order", f"{len(a)} lines"
    if rel.endswith(".json"):
        try:
            if strip_prov(json.loads(old)) == strip_prov(json.loads(new)):
                return "provenance", ""
        except json.JSONDecodeError:
            pass
    if rel.endswith(".csv"):
        (ha, ra, pa), (hb, rb, _) = csv_without_prov(a), csv_without_prov(b)
        if pa and ha == hb and ra == rb:
            return "provenance", "columns " + ",".join(pa)
    sa, sb = set(a), set(b)
    return "content", f"{len(a)} -> {len(b)} lines, {len(sa - sb)} removed / {len(sb - sa)} added (as sets)"


def main(out: Path) -> None:
    names = [n for n in git("diff", "--name-only", "--relative").split("\n") if n]
    rows = [(n, *classify(n)) for n in names]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "kind", "detail"])
        w.writerows(rows)
    for kind in ("missing", "content", "binary", "provenance", "order"):
        sel = [r for r in rows if r[1] == kind]
        print(f"{kind}: {len(sel)}")
        for r in sel:
            print(f"  {r[0]}  {r[2]}")
    print("saved", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ACTA / "results" / "reproduce_logs" / "compare_regen.csv")
