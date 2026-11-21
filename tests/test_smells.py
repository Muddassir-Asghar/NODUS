from src.common.smells import (DESIGN_SMELL_TYPES, SMELL_SPECS, canonical_smell, classify_oracle_record, spec)


def test_phase4_mislabels_are_corrected():
    assert classify_oracle_record("AutoOracle_Smellcheck", "Smellcheck SC601 (Extract Constant): 42", "Primitive Obsession") == "Magic Number"
    assert classify_oracle_record("AutoOracle_Smellcheck", "Smellcheck SC202 (Rename Result Variables): x", "Long Parameter List") == "Naming"
    assert classify_oracle_record("AutoOracle_Smellcheck", "Smellcheck SC208 (Remove Unused Parameters): a", "Long Parameter List") == "Unused Parameter"
    assert classify_oracle_record("AutoOracle_Radon", "Radon CC=22 (Rank D) exceeds threshold 15", "Long Method") == "Complex Method"
    assert classify_oracle_record("AutoOracle_Radon", "Radon Maintainability Index=12.00 (Rank C)", "Complex Method") == "Low Maintainability"


def test_design_flags():
    assert not spec("Magic Number").design and not spec("Naming").design
    assert spec("Large Class").design and spec("Large Class").scope == "class"
    assert spec("Long Parameter List").scope == "signature"
    assert "God Module" not in DESIGN_SMELL_TYPES        # module scope: not node-projectable
    assert all(SMELL_SPECS[s].design for s in DESIGN_SMELL_TYPES)


def test_pylint_symbols():
    assert classify_oracle_record("AutoOracle_Pylint", "Pylint too-many-arguments (R0913): ...", "") == "Long Parameter List"
    assert classify_oracle_record("AutoOracle_Pylint", "Pylint too-many-branches (R0912): ...", "") == "Complex Method"
    assert classify_oracle_record("AutoOracle_Pylint", "Pylint too-many-lines (C0302): ...", "") == "God Module"


def test_aliases():
    assert canonical_smell("LongTernaryConditionalExpression") == "Long Ternary Conditional Expression"
    assert canonical_smell("God Class") == "Large Class"
    assert canonical_smell("data clumps") == "Data Clumps"
    assert canonical_smell("something new") == "Other"
