"""H9: 정적 스캔 — 'CCX a b t' 가 대상 t 가 0 인 상태 (HMR/R 직후 또는 미사용) 에서 실행되고, 이후 a, b, t 에 쓰기 없이
같은 'CCX a b t' (제어 순서 무관) 가 다시 나오면 두 번째는 t 를 0 으로 되돌리는 역계산 → HMR t + (결과=1 이면 CZ a b) 로
바꿔 Toffoli 0. 조건 블록 안 / 블록 경계를 넘는 쌍은 제외. 회로 텍스트만 읽는다 (실행 없음).
Usage: uv run python src/ccx_pair_scan.py <file.kmx>"""
import sys, re
path = sys.argv[1]
zero = {}        # qubit -> True if known |0>
regq = set()
with open(path) as fh0:
    for line in fh0:
        if line.startswith("APPEND_TO_REGISTER"): regq.add(int(line.split()[1][1:]))
        elif not line.startswith(("REGISTER", "INFO")): break
class Z0(dict):
    def get(self, k, d=None):
        return dict.get(self, k, k not in regq)
zero = Z0()
pending = {}     # target qubit -> (frozenset(a,b), line) for a fresh CCX awaiting partner
by_ctrl = {}     # control qubit -> set of targets whose pending CCX uses it
depth = 0; n = 0; pairs = 0; fresh_ccx = 0; total_ccx = 0
examples = []
def kill(q):
    """q 가 쓰였다: q 를 대상 또는 제어로 갖는 pending 무효화."""
    if q in pending:
        a_b = pending.pop(q)[0]
        for c in a_b:
            s = by_ctrl.get(c)
            if s: s.discard(q)
    for t in list(by_ctrl.get(q, ())):
        if t in pending:
            a_b = pending.pop(t)[0]
            for c in a_b:
                s = by_ctrl.get(c)
                if s: s.discard(t)
    by_ctrl.pop(q, None)
qre = re.compile(r"q(\d+)")
with open(path) as fh:
    for line in fh:
        if line.startswith(("REGISTER", "APPEND", "INFO")): continue
        n += 1
        parts = line.split()
        if not parts: continue
        op = parts[0]
        if op == "PUSH_CONDITION":
            depth += 1; continue
        if op == "POP_CONDITION":
            depth -= 1; continue
        cond = " if " in line
        qs = [int(m) for m in qre.findall(" ".join(parts[1:]).split(" if ")[0])]
        if op == "CCX":
            total_ccx += 1
            a, b, t = qs
            if depth == 0 and not cond:
                p = pending.get(t)
                if p is not None and p[0] == frozenset((a, b)):
                    pairs += 1
                    if len(examples) < 5: examples.append((p[1], n, line.strip()))
                    kill(t); zero[t] = True   # after uncompute t is zero
                    continue
                if zero.get(t, False):
                    fresh_ccx += 1
                    kill(t)
                    pending[t] = (frozenset((a, b)), n)
                    by_ctrl.setdefault(a, set()).add(t); by_ctrl.setdefault(b, set()).add(t)
                    zero[t] = False
                    continue
            kill(t); zero[t] = False
            continue
        # writes
        if op in ("HMR", "R", "M", "MR"):
            for q in qs: kill(q); zero[q] = True
            continue
        if op in ("CX", "CNOT"):
            t = qs[-1]; kill(t); zero[t] = False
            continue
        if op in ("X",):
            for q in qs: kill(q); zero[q] = False
            continue
        if op in ("SWAP", "CSWAP"):
            for q in (qs if op == "SWAP" else qs[1:]):
                kill(q); zero[q] = False
            continue
        if op in ("CZ", "Z", "Z_POW", "S", "T", "NEG", "CCZ"):
            continue  # diagonal: no value change
        # unknown op: conservatively kill all its qubits
        for q in qs: kill(q); zero[q] = False
print(f"lines {n}, CCX {total_ccx}, fresh CCX (top-level, target known 0) {fresh_ccx}, undo pairs (second CCX replaceable by HMR+CZ) {pairs}")
for e in examples: print("  example", e)
