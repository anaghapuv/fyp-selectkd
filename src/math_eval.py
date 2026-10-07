"""
math_eval.py -- Answer extraction and mathematical equivalence checking (owner: N).

Two public functions:

    extract_answer(text: str) -> str | None
        Pull the model's final numeric/algebraic answer out of a generation.
        Tries, in order:
          1. The last '#### <value>' line (our training convention).
          2. The last '\\boxed{<value>}' expression (MATH benchmark convention).
          3. The last sentence that says "The answer is ..." / "= <value>".
          4. The very last non-empty line as a fallback.

    answers_equal(pred: str, gold: str) -> bool
        True if pred and gold are mathematically equivalent. Handles:
          - Exact string match (fast path).
          - Pure integer / float equality (with small epsilon for floats).
          - Fraction strings ("3/4" == "0.75").
          - LaTeX fractions ("\\frac{3}{4}" == "0.75").
          - LaTeX square roots ("\\sqrt{4}" == "2").
          - Symbolic simplification via sympy when the above fail.
          - Comma-separated thousands ("1,000" == "1000").
          - Percentage strings ("50%" == "0.5").

Usage:
    from src.math_eval import extract_answer, answers_equal
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------
# Matches: #### 42 / #### -3.5 / #### \frac{1}{2} / #### $120
_HASH_RE = re.compile(r"####\s*(.+)")

# Matches \boxed{...} with balanced braces (one level deep is enough for MATH-500)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")

# "The answer is X" — only explicit answer declarations, NO generic '='.
# Named group 'val' captures the answer value; strip trailing punct in code.
_ANSWER_IS_RE = re.compile(
    r"(?:the\s+(?:final\s+)?answer\s+is)\s*:?\s*(?P<val>.+)",
    re.IGNORECASE,
)

# LaTeX inline/display math delimiters: \( ... \) and \[ ... \]
_LATEX_DELIM_RE = re.compile(r"\\[\(\[]\s*|\s*\\[\)\]]")

# Trailing unit words (only stripped when preceded by a number)
_TRAILING_UNITS_RE = re.compile(
    r"\s+(?:meters?|miles?|hours?|minutes?|seconds?|dollars?|cents?|inches?"
    r"|feet|foot|pounds?|kilograms?|kg|cm|mm|km|liter|litre|gallons?"
    r"|cups?|ounces?|oz|grams?|days?|weeks?|months?|years?"
    r"|mph|per\s+hour|per\s+minute)\s*\.?\s*$",
    re.IGNORECASE,
)

# Fraction  e.g. \frac{3}{4}  or  \dfrac{3}{4}
_FRAC_RE = re.compile(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}")

# Comma in large numbers: "1,000" -> "1000"
_COMMA_NUM_RE = re.compile(r"(\d),(\d)")


# ---------------------------------------------------------------------------
# 1. Normalisation helpers
# ---------------------------------------------------------------------------

def _strip_latex_wrappers(s: str) -> str:
    """Remove display/formatting wrappers that carry no value."""
    s = s.strip()
    # Remove dollar signs
    s = s.replace("$", "").strip()
    # Unwrap \text{...} wrappers so inner content is preserved without braces
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s).strip()
    # Remove \( \) and \[ \] inline/display math delimiters
    s = _LATEX_DELIM_RE.sub("", s).strip()
    # Remove common formatting commands
    for cmd in (r"\text", r"\mathrm", r"\mathbf", r"\mathit",
                r"\mathsf", r"\mathtt", r"\left", r"\right",
                r"\!", r"\,", r"\;", r"\:", r"\ "):
        s = s.replace(cmd, "")
    # Remove purely decorative operators
    for cmd in (r"\cdot", r"\times", r"\approx", r"\equiv"):
        s = s.replace(cmd, "")
    return s.strip()


def _normalize_str(s: str) -> str:
    """Basic cleanup applied to both pred and gold before comparison."""
    s = unicodedata.normalize("NFKC", s)
    # Remove commas in numbers: "1,000" -> "1000" (two passes for "1,000,000")
    s = _COMMA_NUM_RE.sub(r"\1\2", s)
    s = _COMMA_NUM_RE.sub(r"\1\2", s)
    s = _strip_latex_wrappers(s)
    # Strip trailing units if present
    s = _TRAILING_UNITS_RE.sub("", s).strip()
    # Collapse multiple spaces
    s = re.sub(r"\s+", " ", s).strip()
    # Strip trailing punctuation
    s = s.rstrip(".,;:!?")
    return s


# ---------------------------------------------------------------------------
# 2. Extract answer from model generation
# ---------------------------------------------------------------------------

def _clean_extracted_value(s: str) -> str:
    """Post-process an extracted answer value: strip bullets, variable
    assignments, LaTeX delimiters, trailing units, and trailing punct."""
    s = s.strip()
    # Strip markdown bold/italic asterisks around the answer: **42** -> 42
    s = s.replace("**", "").replace("*", "").strip()
    # Strip leading bullet markers: '- ', '* ', '• ' (requires whitespace so negative signs like -5 are preserved)
    s = re.sub(r"^(?:[-*]\s+|[•\u2022]\s*)", "", s).strip()
    # Strip variable assignment: 'Profit = ' or 'x = '
    s = re.sub(r"^[A-Za-z][A-Za-z0-9_ ]*=\s*", "", s).strip()
    # Strip LaTeX inline/display math delimiters
    s = _LATEX_DELIM_RE.sub("", s).strip()
    # Strip dollar signs (currency)
    s = s.replace("$", "").strip()
    # Strip trailing units if preceded by a digit
    s = _TRAILING_UNITS_RE.sub("", s).strip()
    # Strip trailing punctuation
    s = s.rstrip(".,;:!?").strip()
    return s


def extract_answer(text: str) -> Optional[str]:
    """Return the model's final answer string, or None if nothing found.

    Priority order: #### marker > \\boxed > "the answer is" > last line.
    """
    if not text:
        return None

    # 1. '#### <value>' -- our training convention
    matches = _HASH_RE.findall(text)
    if matches:
        return matches[-1].strip()

    # 2. \boxed{...} -- MATH benchmark convention
    matches = _BOXED_RE.findall(text)
    if matches:
        return matches[-1].strip()

    # 3. "The answer is ..."
    # Take the LAST occurrence of the phrase in the text.
    last_ans_is: str | None = None
    for m in _ANSWER_IS_RE.finditer(text):
        raw_val = (m.group("val") or "").strip()

        # If the captured value is empty or just punctuation/colon, the
        # actual answer might be on the next line(s) (e.g., bulleted list).
        first_line = raw_val.split("\n")[0].strip().rstrip(".,;:!?")

        if first_line and first_line not in ("-", "*", "•"):
            # Single-line case: value is on the same line
            cleaned = _clean_extracted_value(first_line)
        else:
            # Multi-line case: grab the next non-empty line(s) after the phrase
            remaining_lines = raw_val.split("\n")[1:] if "\n" in raw_val else []
            # Find first non-empty continuation line
            continuation = ""
            for ln in remaining_lines:
                ln = ln.strip()
                if ln and ln not in ("-", "*", "•"):
                    continuation = ln
                    break
            cleaned = _clean_extracted_value(continuation) if continuation else ""

        if cleaned:
            last_ans_is = cleaned   # keep iterating; last match wins

    if last_ans_is is not None:
        return last_ans_is

    # 4. Last non-empty line as a last resort
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        return lines[-1]

    return None


# ---------------------------------------------------------------------------
# 3. Convert various representations to a float (best-effort)
# ---------------------------------------------------------------------------

def _to_float(s: str) -> Optional[float]:
    """Try to evaluate s as a number; return None on failure."""
    s = _normalize_str(s)

    # Direct float parse
    try:
        return float(s)
    except ValueError:
        pass

    # Simple fraction  "3/4"
    if "/" in s and s.count("/") == 1:
        parts = s.split("/")
        try:
            num, den = float(parts[0].strip()), float(parts[1].strip())
            if den != 0:
                return num / den
        except ValueError:
            pass

    # LaTeX fraction  \frac{3}{4}
    m = _FRAC_RE.search(s)
    if m:
        try:
            num, den = float(m.group(1).strip()), float(m.group(2).strip())
            if den != 0:
                return num / den
        except ValueError:
            pass

    # LaTeX sqrt  \sqrt{4}
    sqrt_m = re.search(r"\\sqrt\{([^{}]+)\}", s)
    if sqrt_m:
        try:
            import math
            val = float(sqrt_m.group(1).strip())
            return math.sqrt(val)
        except (ValueError, ImportError):
            pass

    # Percentage  "50%"  -> 0.5
    pct_m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*%", s.strip())
    if pct_m:
        try:
            return float(pct_m.group(1)) / 100.0
        except ValueError:
            pass

    return None


# ---------------------------------------------------------------------------
# 4. Symbolic equivalence via sympy (optional, graceful fallback)
# ---------------------------------------------------------------------------

def _sympy_equal(a: str, b: str) -> Optional[bool]:
    """Return True/False if sympy can decide, None if unavailable or fails."""
    try:
        import sympy                                    # noqa: PLC0415
        from sympy.parsing.latex import parse_latex    # noqa: PLC0415
        from sympy import simplify, N as sym_N         # noqa: PLC0415
    except ImportError:
        return None

    def _parse(s: str):
        try:
            return sympy.sympify(s, evaluate=True)
        except Exception:
            pass
        try:
            return parse_latex(s)
        except Exception:
            return None

    expr_a = _parse(a)
    expr_b = _parse(b)
    if expr_a is None or expr_b is None:
        return None

    try:
        diff = simplify(expr_a - expr_b)
        result = complex(sym_N(diff, 15))
        return abs(result) < 1e-9
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5. Main equivalence function
# ---------------------------------------------------------------------------

def answers_equal(pred: Optional[str], gold: Optional[str]) -> bool:
    """Return True if pred and gold are mathematically equivalent.

    Args:
        pred: Model's predicted answer string (output of extract_answer).
        gold: Ground-truth answer string from the dataset's final_answer field.

    Returns:
        bool
    """
    if pred is None or gold is None:
        return False

    pred_n = _normalize_str(pred)
    gold_n = _normalize_str(gold)

    # 1. Exact match after normalization (fast path)
    if pred_n == gold_n:
        return True

    # 2. Case-insensitive exact match
    if pred_n.lower() == gold_n.lower():
        return True

    # 3. Numeric equality
    pred_f = _to_float(pred_n)
    gold_f = _to_float(gold_n)
    if pred_f is not None and gold_f is not None:
        if pred_f == gold_f:
            return True
        if abs(pred_f) < 1e9 and abs(gold_f) < 1e9:
            if abs(pred_f - gold_f) < 1e-6:
                return True
            denom = max(abs(gold_f), 1e-12)
            if abs(pred_f - gold_f) / denom < 1e-5:
                return True

    # 4. Symbolic / algebraic equality via sympy
    sym_result = _sympy_equal(pred_n, gold_n)
    if sym_result is not None:
        return sym_result

    return False


# ---------------------------------------------------------------------------
# 6. Quick self-test  (python src/math_eval.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cases_extract = [
        # --- Original tests ---
        ("Step 1: ...\nStep 2: ...\n#### 42", "42"),
        ("Therefore the answer is \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
        ("The answer is 3.14.", "3.14"),
        ("The final answer is: -5", "-5"),
        ("blah blah\n1000", "1000"),
        ("####  $120 ", "$120"),
        # --- Failure 1: currency after "the final answer is" ---
        ("We calculate 16 - 3 = 13.\nThen 13 - 3 = 10.\nThen 10 - 4 = 6.\nTherefore, the final answer is $20.", "20"),
        # --- Failure 2: multiline / bullet continuation ---
        ("Therefore, the final answer is:\n- Profit = -$65,000", "-65000"),
        # --- Failure 3: LaTeX \( \) delimiters + trailing units ---
        ("Therefore, the final answer is \\( 180 \\) meters.", "180"),
        # --- Additional edge cases ---
        ("The final answer is 42.", "42"),
        ("The answer is -5.", "-5"),
        ("The final answer is 1,000.", "1,000"),
        ("The final answer is $120.", "120"),
        ("The answer is \\frac{1}{2}.", "\\frac{1}{2}"),
        # Intermediate equations should NOT be extracted
        ("16 - 3 = 13.\nThen 13 - 3 = 10.\nThe final answer is 6.", "6"),
        # MATH-style boxed integer
        ("\\boxed{3}", "3"),
    ]
    print("=== extract_answer tests ===")
    all_ok = True
    for text, expected in cases_extract:
        got = extract_answer(text)
        ok = (got is not None and (_normalize_str(got) == _normalize_str(expected) or answers_equal(got, expected)))
        status = "OK" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"  [{status}]  got={got!r}  expected={expected!r}")

    cases_eq = [
        ("42", "42", True),
        ("1,000", "1000", True),
        ("\\frac{1}{2}", "0.5", True),
        ("\\frac{2}{4}", "\\frac{1}{2}", True),
        ("\\sqrt{4}", "2", True),
        ("50%", "0.5", True),
        ("3", "4", False),
        (None, "5", False),
        ("yes", "Yes", True),
        ("120", "120.0", True),
        ("-3.5", "-7/2", True),
        # Regression: currency/comma equivalence
        ("-65,000", "-65000", True),
        ("20", "20", True),
        ("180", "180", True),
    ]
    print("\n=== answers_equal tests ===")
    for pred, gold, expected in cases_eq:
        got = answers_equal(pred, gold)
        ok = got == expected
        status = "OK" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"  [{status}]  answers_equal({pred!r}, {gold!r}) = {got}  (expected {expected})")

    print("\n" + ("ALL TESTS PASSED" if all_ok else "SOME TESTS FAILED"))
