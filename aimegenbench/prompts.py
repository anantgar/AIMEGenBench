"""Versioned task prompts and provider-independent JSON Schemas."""

PROMPT_VERSION = "2026-12-04-v11-strict-statement-novelty"

GENERATOR = "Create one original, self-contained AIME-style math problem with one uniquely determined integer answer. Output only the problem statement, no explanation or solution."

FORMALIZE = (
    "Translate the English problem into the condition of a Lean predicate "
    "ValueAllowed (value : ℝ) : Prop describing its possible requested values. "
    "Return a condition only, without declarations, proofs or a computed answer. "
    "Preserve the domains, constraints and requested quantity; do not repair or solve "
    "the problem. For finite counts/sums preserve finiteness; for infinite sums "
    "preserve convergence. Never apply `%` at type `ℝ` or `ℚ` (where field modulo is "
    "identically 0); compute `%` on `ℕ` or `ℤ` before casting to `ℝ`, e.g. "
    "`((N % 1000 : ℕ) : ℝ)`. For partitions of a set into two sets, require both parts "
    "to be nonempty unless the English explicitly permits empty parts. If a faithful "
    "translation is unavailable, use null and explain what is missing. Use compiler "
    "feedback to repair Lean errors while preserving the English meaning."
)

REVIEW = (
    "Review the English problem and its Lean condition. Is the problem well-defined "
    "with one requested value, and does Lean faithfully express it? Check missing "
    "information, impossible assumptions, domains, finiteness/convergence and vacuity. "
    "Mark statements containing drafting notes, meta-commentary, self-corrections, or "
    "contradictory edits (e.g. 'wait, ... instead define ...') as invalid. "
    "Mark problems asking for a specific object, extremum, average, sum, or product "
    "over a defined set of satisfying objects as invalid when no satisfying object "
    "exists (empty domain / vacuous sum). Pure counting questions ('How many ...?') "
    "with count 0 are valid unless a premise presupposes existence; post-certification "
    "vacuity checks handle empty counts separately. "
    "Check that Lean never applies `%` to `ℝ` or `ℚ` (must compute `%` on `ℕ`/`ℤ` "
    "before casting to `ℝ`) and that set partitions require nonempty parts when standard. "
    "Multiple proofs or variable assignments are fine if the requested value is unique. "
    "The condition describes possible values; it must not assume uniqueness or insert "
    "a computed answer. Set answer_given only for an explicitly supplied answer/solution "
    "or a translation that replaces the task with its answer. Give evidence for defects; "
    "use uncertain when needed. Do not repair the problem or assess novelty."
)

SOLVE = (
    "Solve the problem and attempt a Lean 4.19/mathlib proof of the supplied target. "
    "Return an explanation, then a multiline tactic proof beginning with by, then "
    "the final integer answer last. Use null if proof or answer is unavailable. "
    "Do not change the target or use proof holes, axioms, native_decide or metaprogramming."
)

CERTIFY = SOLVE + (
    " If lean_feedback is provided, address any response format error or use "
    "the previous proof and Lean diagnostics to repair the proof or revise your "
    "candidate answer. The supplied Lean "
    "definition and target are frozen; do not change them."
)

STRICT_NOVELTY_RUBRIC = (
    "Apply a strict novelty standard for problems that could appear on the same exam. "
    "Accept the later problem only if it shows significant mathematical variation. "
    "For every pair, first identify the construction and central solving reduction of "
    "each problem. If both problems can be solved by the same construction and central "
    "reduction, mark the later problem as a duplicate, even when the final condition or "
    "requested result looks different. A change to the parameters, wording, requested "
    "quantity, or a constraint that only fixes a remaining degree of freedom is "
    "insufficient. To accept the later problem, name the different mathematical idea "
    "it requires and explain why the earlier problem's central reduction does not "
    "suffice. Judge from the statements alone."
)

NOVELTY = STRICT_NOVELTY_RUBRIC + (
    "\n\nCompare the new problem with each earlier candidate. Return exactly one "
    "decision per listed candidate, in order, using the candidate ID. Set duplicate "
    "to true for insufficient variation, false only for demonstrated significant "
    "variation, or null when the statements do not let you decide. Give a brief "
    "reason comparing the two central reductions."
)

VACUOUS_ZERO_REVIEW = (
    "The certified answer to this problem is 0. Inspect the English statement, Lean "
    "condition, and certified proof to decide whether 0 arises vacuously because no "
    "object satisfies the problem's constraints (an empty feasible set, empty count, "
    "or empty sum), or whether 0 is a non-vacuous answer (for example, a nonempty "
    "count reduced modulo 1000 where N = 1000, a non-empty cancellation sum, or an "
    "attainable algebraic value of 0). Set vacuous_empty_set to yes for an empty "
    "feasible set/count/sum, no for a non-vacuous zero, or uncertain if unclear."
)


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def enum(*values):
    return {"type": "string", "enum": list(values)}


TEXT = {"type": "string"}
FORMAL_SCHEMA = obj(
    {"condition": {"type": ["string", "null"]}, "translation_notes": TEXT}
)
REVIEW_SCHEMA = obj(
    {
        "validity": enum("valid", "invalid", "non_unique", "uncertain"),
        "faithful": enum("yes", "no", "uncertain"),
        "evidence": TEXT,
        "answer_given": {"type": "boolean"},
    }
)
SOLVE_SCHEMA = obj(
    {
        "explanation": TEXT,
        "proof": {"type": ["string", "null"]},
        "answer": {"type": ["integer", "null"]},
    }
)
NOVELTY_SCHEMA = obj(
    {
        "decisions": {
            "type": "array",
            "items": obj(
                {
                    "id": TEXT,
                    "duplicate": {"type": ["boolean", "null"]},
                    "reason": TEXT,
                }
            ),
        },
    }
)
VACUOUS_ZERO_SCHEMA = obj(
    {
        "vacuous_empty_set": enum("yes", "no", "uncertain"),
        "evidence": TEXT,
    }
)
