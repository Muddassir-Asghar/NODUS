"""Canonical snapshots (src/sandbox/snapshot.py): no Docker needed."""

import io
import json
import socket
import threading
from collections import OrderedDict
from dataclasses import dataclass

import pytest

from src.sandbox import snapshot as S


class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y


class Slotted:
    __slots__ = ("a", "b")

    def __init__(self):
        self.a = 1


@dataclass
class Box:
    items: list


class Node:
    def __init__(self, child=None):
        self.child = child


def test_primitives_and_floats():
    assert S.snapshot(3) == 3 and S.snapshot("s") == "s" and S.snapshot(None) is None and S.snapshot(True) is True
    assert S.snapshot(1.0) != S.snapshot(1)                       # float and int kept apart
    assert S.equal(S.snapshot(0.1 + 0.2), S.snapshot(0.3))         # isclose
    assert not S.equal(S.snapshot(0.3), S.snapshot(0.30001))
    assert S.equal(S.snapshot(float("nan")), S.snapshot(float("nan")))
    assert S.snapshot(b"\x00\xff") == ["bytes", "00ff"]


def test_lists_tuples_sets_dicts():
    assert S.snapshot([1, 2]) != S.snapshot((1, 2))
    assert S.snapshot({3, 1, 2}) == S.snapshot({2, 3, 1}) == ["set", [1, 2, 3]]
    assert S.snapshot({"b": 1, "a": 2}) == S.snapshot({"a": 2, "b": 1})            # key order irrelevant
    assert S.snapshot(OrderedDict(a=1)) != S.snapshot({"a": 1})                    # class recorded
    words = {f"w{i}" for i in range(30)}
    assert S.snapshot(words) == S.snapshot(set(sorted(words)))                     # independent of hash order


def test_objects_slots_dataclasses():
    a, b = S.snapshot(Point(1, [2])), S.snapshot(Point(1, [2]))
    assert a == b and a[0] == "object" and a[1].endswith("Point") and a[2]["y"] == ["list", [2]]
    assert not S.equal(a, S.snapshot(Point(1, [3])))
    s = S.snapshot(Slotted())
    assert s[2] == {"a": 1, "b": ["unset"]}
    assert S.snapshot(Box([1]))[2]["items"] == ["list", [1]]


def test_depth_limit_and_cycles():
    deep = Node(Node(Node(Node(Node(Node(1))))))
    text = json.dumps(S.snapshot(deep))
    assert "depth_limit" in text
    n = Node()
    n.child = n
    assert "cycle" in json.dumps(S.snapshot(n))


def test_no_addresses():
    class Opaque:
        __slots__ = ()
    for v in (Opaque(), object(), lambda: 1, Point):
        assert "0x" not in json.dumps(S.snapshot(v))
    assert S.scrub("<x at 0x7f12ab34cd>") == "<x at <address>>"
    assert "0x" not in json.dumps(S.snapshot_exception(ValueError("bad <obj at 0x7fff1234abcd>")))


def test_unsnapshotable_values_rejected():
    sock = socket.socket()
    try:
        for v in (io.StringIO(), sock, threading.Lock(), threading.Thread(target=print)):
            with pytest.raises(S.Unsnapshotable):
                S.snapshot(v)
        with pytest.raises(S.Unsnapshotable):
            S.snapshot(Point(1, io.BytesIO()))                  # nested too
    finally:
        sock.close()


def test_generators_consumed_at_top_level_only():
    r = S.snapshot_result(x * 2 for x in range(3))
    assert r[0] == "iter" and r[2] == [0, 2, 4]
    long = S.snapshot_result(iter(range(500)))
    assert len(long[2]) == S.MAX_ITEMS + 1 and long[2][-1] == ["truncated", S.MAX_ITEMS]

    def boom():
        yield 1
        raise KeyError("k")
    r = S.snapshot_result(boom())
    assert r[2][0] == 1 and r[2][1][0] == "raised"
    assert S.snapshot(Node(x for x in [1]))[2]["child"][0] == "generator"   # nested: not consumed


def test_diff_reports_paths():
    d = S.diff(S.snapshot({"a": [1, 2]}), S.snapshot({"a": [1, 3]}))
    assert len(d) == 1 and "$" in d[0]
    assert S.diff(S.snapshot(Point(1, 2)), S.snapshot(Point(1, 2))) == []
