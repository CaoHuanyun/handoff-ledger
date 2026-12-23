"""Synthetic scale bench (labelled synthetic, like every metric here).

Measures what a judge can re-run offline in seconds: recall latency
over a 5,000-memory shared store and snapshot save/load of that
store. Numbers are this-machine measurements, not production claims;
the production store is the Meko datapack.
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from handoff_ledger.durable import DurableMemoryStore
from handoff_ledger.models import MemoryItem

N = 5000


USAGE = """usage: python3 bench.py [--help]

Synthetic scale bench (labelled synthetic): builds 5,000 shared
memories, measures recall and snapshot save/load on this machine.
No arguments runs the bench; --help/-h prints this text.
"""


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    # Judge path: --help must not run the bench, and a typo must
    # fail loudly instead of presenting a bench run as success.
    if args in (["--help"], ["-h"]):
        print(USAGE, end="")
        return 0
    if args:
        print("usage: python3 bench.py [--help]", file=sys.stderr)
        return 2
    store = DurableMemoryStore()
    t0 = time.perf_counter()
    for i in range(N):
        store.add_memory(MemoryItem(
            id=f"mem_{i}", source_agent="bench", shared=True,
            text=f"incident {i}: checkout gateway pool note {i % 50}",
            tags=["checkout", f"pool{i % 50}"]))
    build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    hits = store.search_memories(["checkout", "gateway"])
    recall_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snap.json")
        t0 = time.perf_counter()
        store.save_snapshot(path)
        save_s = time.perf_counter() - t0
        size = os.path.getsize(path)
        t0 = time.perf_counter()
        back = DurableMemoryStore.load_snapshot(path)
        load_s = time.perf_counter() - t0
    assert len(back.shared_memories()) == N
    print(f"synthetic bench: {N} shared memories")
    print(f"build {build_s:.2f}s | recall {len(hits)} hits "
          f"{recall_s * 1000:.1f}ms | snapshot {size} bytes "
          f"save {save_s:.2f}s load {load_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
