"""
Nodus - canonical, address-free snapshots of values and object state (src/sandbox/snapshot.py).

Characterization tests record what the *original* code does (return value or exception, the
state of observed arguments and of ``self``) and compare the patched code against it. That only
works if a snapshot is a pure function of behaviour:

  * primitives as-is; floats compared with math.isclose(rel_tol=1e-9, abs_tol=1e-12);
  * lists and tuples kept apart; sets and dict keys sorted by their canonical form, so iteration
    order (PYTHONHASHSEED) never leaks in - a value built *from* that order (list(set(...))) does,
    and the recorder drops such cases by running twice with different hash seeds;
  * objects as (qualified class name, canonical vars / slots), depth <= 4, cycles marked;
  * never id(), memory addresses or a default repr.

Values that cannot be snapshot (open files, sockets, threads, locks, ...) raise ``Unsnapshotable``;
the case that produced them is invalid.

This file has no Nodus imports: the characterization harness copies it into the sandbox.
"""

from __future__ import annotations

import collections.abc
import datetime
import decimal
import enum
import fractions
import io
import json
import math
import pathlib
import re
import types
import uuid
from typing import Any, List

MAX_DEPTH = 4
MAX_ITEMS = 100                      # items taken from a returned generator / iterator
MAX_CONTAINER = 1000                 # elements per container
_ADDR = re.compile(r"0x[0-9a-fA-F]{4,}")


class Unsnapshotable(TypeError):
    """The value has identity-bound or external state (file, socket, thread, lock ...)."""


def _qualname(tp: type) -> str:
    return f"{getattr(tp, '__module__', '?')}.{getattr(tp, '__qualname__', tp.__name__)}"


def _unsnapshotable_types() -> tuple:
    out: List[type] = [io.IOBase, types.FrameType, types.CoroutineType]
    import threading
    out += [threading.Thread, type(threading.Lock()), type(threading.RLock()), threading.Condition,
            threading.Event, threading.Semaphore]
    for mod, names in (("socket", ["socket"]), ("selectors", ["BaseSelector"]), ("subprocess", ["Popen"]),
                       ("sqlite3", ["Connection", "Cursor"]), ("asyncio", ["AbstractEventLoop", "Future", "Task"]),
                       ("mmap", ["mmap"]), ("ssl", ["SSLContext", "SSLSocket"]), ("multiprocessing", ["Process"])):
        try:
            m = __import__(mod)
            out += [getattr(m, n) for n in names if isinstance(getattr(m, n, None), type)]
        except Exception:  # noqa: BLE001
            pass
    return tuple(out)


_BAD = _unsnapshotable_types()


def _key(canon: Any) -> str:
    return json.dumps(canon, sort_keys=True, default=str)


def _float(x: float) -> list:
    if math.isnan(x):
        return ["float", "nan"]
    if math.isinf(x):
        return ["float", "inf" if x > 0 else "-inf"]
    return ["float", x]


def scrub(text: str) -> str:
    """Remove memory addresses from a message."""
    return _ADDR.sub("<address>", text)


def snapshot(value: Any, depth: int = MAX_DEPTH) -> Any:
    """Canonical JSON-compatible form of ``value``."""
    return _snap(value, depth, set())


def _scrub_tree(x: Any) -> Any:
    if isinstance(x, str):
        return scrub(x)
    if isinstance(x, list):
        return [_scrub_tree(i) for i in x]
    if isinstance(x, dict):
        return {k: _scrub_tree(v) for k, v in x.items()}
    return x


def snapshot_exception(exc: BaseException) -> list:
    """Exception type, message and arguments; addresses in them (default reprs of objects that
    went into the message) are scrubbed."""
    try:
        args = _scrub_tree(_snap(list(exc.args), 2, set()))
    except Unsnapshotable:
        args = ["opaque", "args"]
    return ["exception", _qualname(type(exc)), scrub(str(exc))[:500], args]


def snapshot_result(value: Any) -> Any:
    """Like ``snapshot`` but a returned generator / iterator is consumed (up to MAX_ITEMS items)."""
    if isinstance(value, (types.GeneratorType, collections.abc.Iterator)) and \
            not isinstance(value, (str, bytes, list, tuple, dict, set, frozenset, io.IOBase)):
        items: List[Any] = []
        try:
            for i, item in enumerate(value):
                if i >= MAX_ITEMS:
                    items.append(["truncated", MAX_ITEMS])
                    break
                items.append(_snap(item, MAX_DEPTH, set()))
        except Unsnapshotable:
            raise
        except Exception as e:  # noqa: BLE001 - raising mid-iteration is behaviour
            items.append(["raised", snapshot_exception(e)])
        return ["iter", _qualname(type(value)), items]
    return snapshot(value)


def _snap(v: Any, depth: int, path: set) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, enum.Enum):
        return ["enum", _qualname(type(v)), v.name]
    tp = type(v)
    if tp is int:
        return v
    if tp is float:
        return _float(v)
    if tp is str:
        return v
    if tp in (bytes, bytearray):
        return [tp.__name__, v.hex()]
    if tp is complex:
        return ["complex", _float(v.real), _float(v.imag)]
    if isinstance(v, _BAD):
        raise Unsnapshotable(f"cannot snapshot a {_qualname(tp)}")
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return [_qualname(tp), v.isoformat()]
    if isinstance(v, datetime.timedelta):
        return ["timedelta", v.total_seconds()]
    if isinstance(v, (decimal.Decimal, fractions.Fraction, uuid.UUID)):
        return [_qualname(tp), str(v)]
    if isinstance(v, pathlib.PurePath):
        return [_qualname(tp), str(v)]
    if isinstance(v, re.Pattern):
        return ["pattern", v.pattern if isinstance(v.pattern, str) else v.pattern.hex(), v.flags]
    if isinstance(v, range):
        return ["range", v.start, v.stop, v.step]
    if isinstance(v, type):
        return ["type", _qualname(v)]
    if isinstance(v, types.ModuleType):
        return ["module", v.__name__]
    if isinstance(v, (types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.BuiltinMethodType,
                      types.MethodWrapperType, types.WrapperDescriptorType, functools_partial_type())):
        name = getattr(v, "__qualname__", None) or getattr(getattr(v, "func", None), "__qualname__", "?")
        return ["callable", f"{getattr(v, '__module__', None) or '?'}.{name}"]
    if isinstance(v, BaseException):
        return snapshot_exception(v)
    if isinstance(v, (types.GeneratorType, types.AsyncGeneratorType)):
        return ["generator", _qualname(tp)]          # not consumed below the top level

    oid = id(v)
    if oid in path:
        return ["cycle", _qualname(tp)]
    if depth < 0:
        return ["depth_limit", _qualname(tp)]
    path = path | {oid}
    d = depth - 1

    def seq(xs) -> list:
        xs = list(xs)
        out = [_snap(x, d, path) for x in xs[:MAX_CONTAINER]]
        if len(xs) > MAX_CONTAINER:
            out.append(["truncated", len(xs)])
        return out

    if tp is list:
        return ["list", seq(v)]
    if tp is tuple:
        return ["tuple", seq(v)]
    if tp in (set, frozenset):
        return [tp.__name__, sorted(seq(v), key=_key)]
    if tp is dict:
        return ["dict", _items(v.items(), d, path)]

    state: dict = {}
    if isinstance(v, (list, tuple)):
        state["__items__"] = seq(v)
    elif isinstance(v, (set, frozenset)):
        state["__items__"] = sorted(seq(v), key=_key)
    elif isinstance(v, collections.abc.Mapping):
        try:
            state["__items__"] = _items(list(v.items()), d, path)
        except Unsnapshotable:
            raise
        except Exception:  # noqa: BLE001 - a broken mapping: fall back to its attributes
            pass
    attrs = _attributes(v)
    if attrs is not None:
        for name in sorted(attrs):
            state[name] = ["unset"] if attrs[name] is _UNSET else _snap(attrs[name], d, path)
        return ["object", _qualname(tp), state]
    if state:
        return ["object", _qualname(tp), state]
    # C-level object without __dict__ / __slots__: its own repr if it is address-free
    if tp.__repr__ is not object.__repr__:
        try:
            r = repr(v)
        except Exception:  # noqa: BLE001
            r = ""
        if r and not _ADDR.search(r):
            return ["repr", _qualname(tp), r[:500]]
    return ["opaque", _qualname(tp)]


def functools_partial_type() -> type:
    import functools
    return functools.partial


def _items(pairs, depth: int, path: set) -> list:
    out = [[_snap(k, depth, path), _snap(val, depth, path)] for k, val in list(pairs)[:MAX_CONTAINER]]
    return sorted(out, key=lambda kv: _key(kv[0]))


def _attributes(v: Any):
    """vars() and __slots__ values, or None if the object has neither."""
    found = False
    out: dict = {}
    d = getattr(v, "__dict__", None)
    if isinstance(d, dict):
        found = True
        out.update(d)
    for cls in type(v).__mro__:
        slots = cls.__dict__.get("__slots__")
        if slots is None:
            continue
        found = True
        for s in ([slots] if isinstance(slots, str) else slots):
            if s in ("__dict__", "__weakref__"):
                continue
            try:
                out[s] = getattr(v, s)
            except AttributeError:
                out[s] = _UNSET
    return out if found else None


_UNSET = object()


# ------------------------------------------------------------------------------------------
# comparison
# ------------------------------------------------------------------------------------------
def _short(x: Any) -> str:
    s = json.dumps(x, default=str)
    return s if len(s) <= 120 else s[:117] + "..."


def diff(a: Any, b: Any, path: str = "$", limit: int = 20) -> List[str]:
    """Differences between two snapshots (empty when equal); floats compared with isclose."""
    out: List[str] = []
    _diff(a, b, path, out, limit)
    return out


def _diff(a: Any, b: Any, path: str, out: List[str], limit: int) -> None:
    if len(out) >= limit:
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == 2 and len(b) == 2 and a[0] == "float" == b[0]:
        x, y = a[1], b[1]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
                out.append(f"{path}: {x!r} != {y!r}")
        elif x != y:
            out.append(f"{path}: {x!r} != {y!r}")
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {_short(a)} != {_short(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, limit)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: {'missing' if k not in a else _short(a[k])} != "
                           f"{'missing' if k not in b else _short(b[k])}")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out, limit)
        return
    if a != b or type(a) is not type(b):
        out.append(f"{path}: {_short(a)} != {_short(b)}")


def equal(a: Any, b: Any) -> bool:
    return not diff(a, b, limit=1)
