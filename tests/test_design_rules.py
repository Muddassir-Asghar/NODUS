"""Rule-based design-smell detectors (src/data_prep/design_rules.py)."""
import ast
import textwrap

from src.data_prep import design_rules as dr


def _types(code, rel="m.py"):
    return sorted(f.smell_type for f in dr.detect_source(textwrap.dedent(code), rel))


def test_feature_envy_flags_method_that_uses_another_objects_data():
    code = """
    class Report:
        def __init__(self):
            self.title = ""
        def total(self, order):
            return order.price * order.qty + order.tax - order.discount + order.shipping
        def header(self):
            return self.title.upper()
    """
    found = [f for f in dr.detect_source(textwrap.dedent(code)) if f.smell_type == "Feature Envy"]
    assert [f.method_name for f in found] == ["total"]


def test_feature_envy_ignores_method_using_own_state():
    code = """
    class Acc:
        def total(self, other):
            return self.a + self.b + self.c + other.x
    """
    assert "Feature Envy" not in _types(code)


def test_data_clumps_need_three_signatures():
    two = "def a(host, port, user): pass\ndef b(host, port, user, pw): pass\n"
    three = two + "def c(host, port, user, timeout=1): pass\n"
    assert "Data Clumps" not in _types(two)
    assert _types(three).count("Data Clumps") == 3


def test_middle_man_class():
    code = """
    class Proxy:
        def __init__(self, impl):
            self._impl = impl
        def get(self, k):
            return self._impl.get(k)
        def put(self, k, v):
            self._impl.put(k, v)
        def size(self):
            return self._impl.size()
    """
    assert "Middle Man" in _types(code)


def test_middle_man_not_flagged_when_methods_add_logic():
    code = """
    class Svc:
        def get(self, k):
            return self.db.get(k) or 0
        def put(self, k, v):
            self.db.put(k, v * 2)
        def size(self):
            return self.db.size()
    """
    assert "Middle Man" not in _types(code)


def test_inappropriate_intimacy_but_not_in_dunder_comparisons():
    intimate = """
    class A:
        def f(self, b):
            return b._x + b._y + self.helper._cache
    """
    eq_only = """
    class P:
        def __eq__(self, other):
            return self._a == other._a and self._b == other._b and self._c == other._c
    """
    assert "Inappropriate Intimacy" in _types(intimate)
    assert "Inappropriate Intimacy" not in _types(eq_only)


def test_refused_bequest_and_speculative_generality():
    code = """
    class Base:
        def run(self):
            x = 1
            return x + 1
        def stop(self):
            raise NotImplementedError
    class Child(Base):
        def run(self):
            pass
    """
    types = _types(code)
    assert "Refused Bequest" in types
    assert "Speculative Generality" in types      # abstract Base with a single subclass


def test_shotgun_surgery_counts_callers_across_classes():
    callers = "\n".join(
        f"class C{i}:\n    def m{i}a(self):\n        normalise_key(1)\n    def m{i}b(self):\n        normalise_key(2)\n"
        for i in range(6))
    code = "def normalise_key(k):\n    return k\n" + callers
    found = [f for f in dr.detect({"m.py": ast.parse(code)}) if f.smell_type == "Shotgun Surgery"]
    assert [f.method_name for f in found] == ["normalise_key"]


def test_parallel_inheritance():
    code = """
    class Shape: pass
    class CircleShape(Shape): pass
    class SquareShape(Shape): pass
    class Renderer: pass
    class CircleRenderer(Renderer): pass
    class SquareRenderer(Renderer): pass
    """
    assert _types(code).count("Parallel Inheritance Hierarchies") == 2


def test_oracle_records_use_canonical_taxonomy(tmp_path):
    from src.common.smells import spec
    from src.data_prep.auto_oracle import AutoOracle
    repo = tmp_path / "raw" / "proj"
    repo.mkdir(parents=True)
    (repo / "m.py").write_text(textwrap.dedent("""
    def a(host, port, user): pass
    def b(host, port, user): pass
    def c(host, port, user): pass
    """))
    recs = AutoOracle(raw_dir=tmp_path / "raw", labels_dir=tmp_path, workers=1).run_design_rules(repo)
    assert {r.smell_type for r in recs} == {"Data Clumps"}
    assert all(r.file_path == "proj/m.py" and r.dataset == "AutoOracle_Design" for r in recs)
    assert spec("Data Clumps").design
