"""Cross-session artifact index over a fake MCP client.

Live Meko MCP has artifact_put/get but no list tool. The live
transport indexes each artifact as a memory record in the datapack;
a NEW transport instance (new session) over the same datapack state
must list artifacts written by the previous session. This fake
client simulates only the MCP tool shapes the transport uses --
it makes no live-Meko claim; live re-verification is pending the
cloud verification run / local server restart (README honest
boundary).
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger.meko_adapter import MekoAdapterStore
from handoff_ledger.meko_live import LiveMekoTransport
from handoff_ledger.models import Artifact


class FakeMekoClient:
    """In-memory MCP stand-in: memories + artifacts per datapack."""

    def __init__(self):
        self.memories = []      # list of text payloads
        self.artifacts = {}     # filename -> content
        self._conv = 0

    def call_tool(self, name, args):
        if name == "conversation_create":
            self._conv += 1
            return {"conversation_id": f"conv-{self._conv}"}
        if name == "artifact_put":
            self.artifacts[args["filename"]] = args["content_base64"]
            return {"content_hash": "hash-" + args["filename"]}
        if name == "memory_add":
            self.memories.append(args["text"])
            return {"id": f"mem-{len(self.memories)}"}
        if name == "memory_get_all":
            return {"memories": [{"text": t} for t in self.memories]}
        raise AssertionError(f"unexpected tool {name}")


def _store(client):
    return MekoAdapterStore(
        LiveMekoTransport(client, "dp-1"), "dp-1")


class ArtifactIndexTest(unittest.TestCase):
    def test_new_session_lists_prior_session_artifacts(self):
        client = FakeMekoClient()
        first = _store(client)
        first.add_artifact(Artifact(name="status-post",
                                    content="all clear",
                                    produced_by="approver"))
        # Brand-new store/transport = new session, same datapack.
        second = _store(client)
        names = [a.name for a in second.artifacts()]
        self.assertEqual(names, ["status-post"])

    def test_index_dedupes_and_ignores_foreign_memories(self):
        client = FakeMekoClient()
        store = _store(client)
        art = Artifact(name="post", content="hi", produced_by="a")
        store.add_artifact(art)
        # Simulate a retried index write + foreign memory noise.
        client.memories.append(client.memories[-1])
        client.memories.append("not json at all")
        client.memories.append(json.dumps(
            {"_hl": "memory", "record": {"id": "x"}}))
        listed = _store(client).artifacts()
        self.assertEqual([a.id for a in listed], [art.id])

    def test_empty_datapack_lists_no_artifacts(self):
        self.assertEqual(_store(FakeMekoClient()).artifacts(), [])


if __name__ == "__main__":
    unittest.main()
