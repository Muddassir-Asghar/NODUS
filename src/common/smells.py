#!/usr/bin/env python3
"""
Nodus - canonical code-smell taxonomy (src/common/smells.py).

Why this module exists
----------------------
The Phase-4 Auto-Oracle mapped tool findings onto smells with substring heuristics,
which produced systematically wrong labels, e.g.

    SC601 "Extract Constant"          (magic numbers)        -> "Primitive Obsession"  (53,821 rows)
    SC202 "Rename Result Variables"   (a naming rule)        -> "Long Parameter List"  (13,006 rows)
    SC208 "Remove Unused Parameters"                         -> "Long Parameter List"
    Radon CC > 15                     (complexity)           -> "Long Method"

This module replaces those heuristics with explicit, reviewable tables and gives every
smell two properties used downstream:

* ``design`` - True for architectural / design smells (the GNN's training target).
  False for code-hygiene findings (magic numbers, naming, idioms ...), which are kept
  in the CSV for reference but never used as positive labels.
* ``scope``  - the code region a finding is projected onto when it is turned into
  node labels (``label_mapper.py``):
      class      -> the enclosing class body
      function   -> the enclosing function/method body
      signature  -> the def/class header lines only (parameters, bases)
      statement  -> the smallest statement containing the anchor line
      module     -> not node-localisable; ignored for node labels
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

SCOPES = ("class", "function", "signature", "statement", "module")


@dataclass(frozen=True)
class SmellSpec:
    name: str
    scope: str
    design: bool
    category: str


_SPECS: List[SmellSpec] = [
    # ---- design smells (GNN targets) -------------------------------------------------
    SmellSpec("Large Class", "class", True, "Bloater"),
    SmellSpec("Long Method", "function", True, "Bloater"),
    SmellSpec("Complex Method", "function", True, "Bloater"),
    SmellSpec("Long Parameter List", "signature", True, "Bloater"),
    SmellSpec("Data Clumps", "signature", True, "Bloater"),
    SmellSpec("Primitive Obsession", "statement", True, "Bloater"),
    SmellSpec("Feature Envy", "function", True, "Coupler"),
    SmellSpec("Inappropriate Intimacy", "class", True, "Coupler"),
    SmellSpec("High Coupling", "class", True, "Coupler"),
    SmellSpec("Low Cohesion", "class", True, "Coupler"),
    SmellSpec("Message Chains", "statement", True, "Coupler"),
    SmellSpec("Middle Man", "class", True, "Coupler"),
    SmellSpec("Duplicate Code", "statement", True, "Dispensable"),
    SmellSpec("Dead Code", "statement", True, "Dispensable"),
    SmellSpec("Lazy Class", "class", True, "Dispensable"),
    SmellSpec("Data Class", "class", True, "Dispensable"),
    SmellSpec("Speculative Generality", "class", True, "Dispensable"),
    SmellSpec("Temporary Field", "class", True, "OO Abuser"),
    SmellSpec("Refused Bequest", "class", True, "OO Abuser"),
    SmellSpec("Deep Inheritance", "class", True, "OO Abuser"),
    SmellSpec("Switch Statements", "statement", True, "OO Abuser"),
    SmellSpec("Alternative Classes", "class", True, "OO Abuser"),
    SmellSpec("Shotgun Surgery", "function", True, "Change Preventer"),
    SmellSpec("Divergent Change", "class", True, "Change Preventer"),
    SmellSpec("Parallel Inheritance Hierarchies", "class", True, "Change Preventer"),
    SmellSpec("Complex Conditional", "statement", True, "Complexity"),
    SmellSpec("Global State", "statement", True, "Coupler"),
    SmellSpec("Long Lambda Function", "statement", True, "Python-specific"),
    SmellSpec("Complex Container Comprehension", "statement", True, "Python-specific"),
    SmellSpec("Long Ternary Conditional Expression", "statement", True, "Python-specific"),
    SmellSpec("Multiply Nested Container", "statement", True, "Python-specific"),
    SmellSpec("Long Scope Chaining", "function", True, "Python-specific"),
    SmellSpec("Long Base Class List", "signature", True, "Python-specific"),
    SmellSpec("Long Message Chain", "statement", True, "Python-specific"),
    # module-level design smells: real, but cannot be projected onto nodes
    SmellSpec("God Module", "module", True, "Bloater"),
    SmellSpec("Low Maintainability", "module", True, "Bloater"),
    SmellSpec("Cyclic Dependency", "module", True, "Coupler"),
    # ---- code-hygiene findings (never positive labels) -------------------------------
    SmellSpec("Magic Number", "statement", False, "Hygiene"),
    SmellSpec("Naming", "statement", False, "Hygiene"),
    SmellSpec("Unused Parameter", "signature", False, "Hygiene"),
    SmellSpec("Encapsulation", "statement", False, "Hygiene"),
    SmellSpec("Non-idiomatic Code", "statement", False, "Hygiene"),
    SmellSpec("Error Handling", "statement", False, "Hygiene"),
    SmellSpec("Async Misuse", "statement", False, "Hygiene"),
    SmellSpec("Mutable Default Argument", "signature", False, "Hygiene"),
    SmellSpec("Comments", "statement", False, "Hygiene"),
    SmellSpec("Other", "statement", False, "Hygiene"),
]

SMELL_SPECS: Dict[str, SmellSpec] = {s.name: s for s in _SPECS}
_LOWER: Dict[str, str] = {s.name.lower(): s.name for s in _SPECS}

# Node-level smell-type vocabulary for the GNN type head: projectable design smells only.
DESIGN_SMELL_TYPES: List[str] = [s.name for s in _SPECS if s.design and s.scope != "module"]
DESIGN_SMELL_TO_IDX: Dict[str, int] = {n: i for i, n in enumerate(DESIGN_SMELL_TYPES)}
NUM_DESIGN_SMELLS = len(DESIGN_SMELL_TYPES)

# Free-text aliases (SmellyCodeDataset ground truth, PySmell file names, legacy CSV values).
_ALIASES: Dict[str, str] = {
    "god class": "Large Class",
    "blob": "Large Class",
    "long function": "Long Method",
    "cyclomatic complexity": "Complex Method",
    "too many parameters": "Long Parameter List",
    "switch statement": "Switch Statements",
    "comment": "Comments",
    "unnecessary comments": "Comments",
    "alternative classes with different interfaces": "Alternative Classes",
    "message chain": "Message Chains",
    "long message chain": "Long Message Chain",
    "lazy element": "Lazy Class",
    "dead code": "Dead Code",
    "duplicated code": "Duplicate Code",
    "duplicate code": "Duplicate Code",
    "parallel inheritance hierarchy": "Parallel Inheritance Hierarchies",
    "global data": "Global State",
    "mutable data": "Global State",
    "complexcontainercomprehension": "Complex Container Comprehension",
    "longbaseclasslist": "Long Base Class List",
    "longlambdafunction": "Long Lambda Function",
    "longmessagechain": "Long Message Chain",
    "longmethod": "Long Method",
    "longparameterlist": "Long Parameter List",
    "longscopechaining": "Long Scope Chaining",
    "longternaryconditionalexpression": "Long Ternary Conditional Expression",
    "multiplynestedcontainer": "Multiply Nested Container",
    "largeclass": "Large Class",
}

# Smellcheck rule code -> canonical smell (verified against the 55 codes present in
# data/labels/nodus_unified_smells.csv; unknown codes fall back to "Other").
SMELLCHECK_CODE_MAP: Dict[str, str] = {
    "SC101": "Encapsulation",            # Remove Setters
    "SC102": "Magic Number",             # Convert Variables to Constants
    "SC103": "Encapsulation",            # Protect Public Attributes
    "SC104": "Non-idiomatic Code",       # Build With The Essence
    "SC106": "Global State",             # Replace Global Variables with DI
    "SC107": "Non-idiomatic Code",       # Replace Sequential IDs
    "SC201": "Long Method",              # Extract Method
    "SC202": "Naming",                   # Rename Result Variables
    "SC203": "Non-idiomatic Code",       # Replace input()
    "SC204": "Non-idiomatic Code",       # Replace NULL with Collection
    "SC205": "Non-idiomatic Code",       # Strip Annotations
    "SC206": "Long Parameter List",      # Reify Parameters
    "SC207": "Non-idiomatic Code",       # Separate Query from Modifier
    "SC208": "Unused Parameter",         # Remove Unused Parameters
    "SC209": "Long Lambda Function",     # Replace Long Lambda with Function
    "SC210": "Complex Method",           # Reduce Cyclomatic Complexity
    "SC211": "Feature Envy",             # Move Method (Feature Envy)
    "SC301": "Large Class",              # Extract Class
    "SC302": "Switch Statements",        # Replace IF with Polymorphism
    "SC304": "Data Class",               # Replace Class with Dataclass
    "SC305": "Non-idiomatic Code",       # Use Unpacking Instead of Indexing
    "SC306": "Lazy Class",               # Remove Lazy Class
    "SC307": "Temporary Field",          # Remove Temporary Field
    "SC308": "Deep Inheritance",         # Deep Inheritance Tree
    "SC309": "Deep Inheritance",         # Wide Hierarchy
    "SC401": "Dead Code",                # Remove Dead Code
    "SC402": "Complex Conditional",      # Replace Nested Conditional with Guard Clauses
    "SC403": "Non-idiomatic Code",       # Replace Loop with Pipeline
    "SC404": "Complex Conditional",      # Decompose Conditional
    "SC405": "Non-idiomatic Code",       # Replace Control Flag with Break
    "SC406": "Complex Container Comprehension",  # Simplify Complex Comprehension
    "SC407": "Non-idiomatic Code",       # Add Default Else Branch
    "SC501": "Error Handling",           # Replace Error Codes with Exceptions
    "SC502": "Message Chains",           # Law of Demeter
    "SC503": "Cyclic Dependency",        # Break Cyclic Import
    "SC504": "God Module",               # Split God Module
    "SC505": "Shotgun Surgery",          # Shotgun Surgery
    "SC506": "Inappropriate Intimacy",   # Inappropriate Intimacy
    "SC508": "High Coupling",            # Unstable Dependency
    "SC509": "Non-idiomatic Code",       # Lazy Re-export Module
    "SC601": "Magic Number",             # Extract Constant
    "SC602": "Error Handling",           # Remove Unhandled Exceptions
    "SC603": "Non-idiomatic Code",       # Replace String Concatenation
    "SC604": "Non-idiomatic Code",       # Replace with contextlib
    "SC605": "Error Handling",           # Remove Empty Catch Block
    "SC606": "Duplicate Code",           # Remove Duplicated Code
    "SC701": "Mutable Default Argument", # Replace Mutable Default Arguments
    "SC702": "Non-idiomatic Code",       # Use Context Managers
    "SC703": "Async Misuse",             # Avoid Blocking Calls in Async Functions
    "SC704": "Async Misuse",             # Sync I/O Imports in Async Module
    "SC801": "Low Cohesion",             # Low Class Cohesion
    "SC802": "High Coupling",            # High Coupling Between Objects
    "SC803": "High Coupling",            # Excessive Fan-Out
    "SC804": "Large Class",              # High Response for Class
    "SC805": "Middle Man",               # Remove Middle Man
}

# Pylint symbol -> canonical smell
PYLINT_SYMBOL_MAP: Dict[str, str] = {
    "too-many-instance-attributes": "Large Class",
    "too-many-public-methods": "Large Class",
    "too-many-ancestors": "Deep Inheritance",
    "too-many-lines": "God Module",
    "too-many-statements": "Long Method",
    "too-many-branches": "Complex Method",
    "too-many-return-statements": "Complex Method",
    "too-many-nested-blocks": "Complex Conditional",
    "too-many-boolean-expressions": "Complex Conditional",
    "too-many-arguments": "Long Parameter List",
    "too-many-positional-arguments": "Long Parameter List",
    "too-few-public-methods": "Lazy Class",
}
PYLINT_ENABLED = "R0902,R0904,R0901,C0302,R0915,R0912,R0911,R1702,R0916,R0913,R0917"


def canonical_smell(name: str) -> str:
    """Normalises any free-text smell name onto the canonical taxonomy ('Other' if unknown)."""
    raw = str(name or "").strip()
    low = raw.lower()
    if low in _LOWER:
        return _LOWER[low]
    if low in _ALIASES:
        return _ALIASES[low]
    squashed = re.sub(r"[^a-z]", "", low)
    if squashed in _ALIASES:
        return _ALIASES[squashed]
    for key, val in _LOWER.items():
        if re.sub(r"[^a-z]", "", key) == squashed:
            return val
    return "Other"


def spec(name: str) -> SmellSpec:
    return SMELL_SPECS[canonical_smell(name)]


_SC_RE = re.compile(r"Smellcheck\s+(SC\d{3})")
_PYLINT_RE = re.compile(r"Pylint\s+([a-z0-9-]+)")


def classify_oracle_record(dataset: str, description: str, smell_type: str) -> str:
    """
    Re-derives the canonical smell of an Auto-Oracle CSV row from its *tool evidence*
    (rule code / symbol / metric in ``description``) rather than its legacy smell_type.
    Lets existing CSVs be corrected without re-running the static-analysis tools.
    """
    ds = str(dataset or "")
    desc = str(description or "")
    if "Smellcheck" in ds or desc.startswith("Smellcheck"):
        m = _SC_RE.search(desc)
        return SMELLCHECK_CODE_MAP.get(m.group(1), "Other") if m else "Other"
    if "Pylint" in ds:
        m = _PYLINT_RE.search(desc)
        if m and m.group(1) in PYLINT_SYMBOL_MAP:
            return PYLINT_SYMBOL_MAP[m.group(1)]
    if "Radon" in ds:
        if "Maintainability" in desc:
            return "Low Maintainability"
        if "CC=" in desc:
            return "Complex Method"
    if "Flake8" in ds:
        return "Complex Method"
    if "AST" in ds:
        if desc.startswith("Class"):
            return "Large Class"
        if desc.startswith("Method"):
            return "Long Method"
    return canonical_smell(smell_type)
