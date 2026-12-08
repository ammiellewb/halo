"""A policy's structured criteria: the field schema, the predicates, and the case generator that labels by construction.

A `PolicySpec` is the hidden ground truth behind one policy text. Cases are drawn from the field schema so that every
one has a known decision: approve, deny with the first failing criterion, or needs_info with the missing field."""

import ast
import operator
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

DECISIONS = ("approve", "deny", "needs_info")
FIELD_TYPES = ("bool", "number", "enum", "string", "date")
CRITERION_KINDS = ("required", "exclusion")

_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_NUMBER_RANGE = (0, 200)


class SpecError(ValueError):
    """A spec that cannot be evaluated: a bad predicate, an unknown field, or a case shape the schema rejects."""


class Undetermined(SpecError):
    """A predicate whose outcome depends on a field the case does not carry."""


_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
)


class Missing:
    """A field the case does not carry. Any comparison with it is undetermined, which propagates like NaN."""

    def __bool__(self) -> bool:
        raise SpecError("undetermined truth value")

    def __eq__(self, other) -> bool:
        return isinstance(other, Missing)

    __hash__ = object.__hash__


MISSING = Missing()


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    description: str
    enum_values: tuple[str, ...] = ()
    unit: str = ""

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise SpecError(f"field {self.name!r} has type {self.type!r}, expected one of {FIELD_TYPES}")
        if self.type == "enum" and len(self.enum_values) < 2:
            raise SpecError(f"enum field {self.name!r} needs at least two values")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise SpecError(f"field name {self.name!r} is not a lowercase identifier")


@dataclass(frozen=True)
class Criterion:
    id: str
    text: str
    predicate: str
    kind: str = "required"

    def __post_init__(self) -> None:
        if self.kind not in CRITERION_KINDS:
            raise SpecError(f"criterion {self.id!r} has kind {self.kind!r}, expected one of {CRITERION_KINDS}")


@dataclass(frozen=True)
class Case:
    values: dict
    decision: str
    criterion: str | None = None
    missing_field: str | None = None
    kind: str = field(default="plain", compare=False)


@dataclass
class PolicySpec:
    policy_id: str
    title: str
    source_url: str
    domain: str
    text: str
    fields: list[Field]
    criteria: list[Criterion]
    scope: str = ""
    notes: str = ""
    _referenced: dict[str, frozenset[str]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        names = {f.name for f in self.fields}
        if len(names) != len(self.fields):
            raise SpecError("duplicate field names")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise SpecError("duplicate criterion ids")
        if not self.criteria:
            raise SpecError("a spec needs at least one criterion")
        for criterion in self.criteria:
            referenced = referenced_fields(criterion.predicate)
            validate_syntax(criterion.predicate)
            unknown = referenced - names
            if unknown:
                raise SpecError(f"criterion {criterion.id!r} references unknown fields {sorted(unknown)}")
            if not referenced:
                raise SpecError(f"criterion {criterion.id!r} references no field")
            self._referenced[criterion.id] = frozenset(referenced)

    @property
    def field_by_name(self) -> dict[str, Field]:
        return {f.name: f for f in self.fields}

    @property
    def anchors(self) -> dict[str, list[float]]:
        """The numeric constants each field is compared against, so drawn values can sit at the policy's thresholds."""
        anchors: dict[str, list[float]] = {}
        for criterion in self.criteria:
            for node in ast.walk(ast.parse(criterion.predicate, mode="eval")):
                if isinstance(node, ast.Compare):
                    sides = [node.left, *node.comparators]
                    names = [n.id for n in sides if isinstance(n, ast.Name)]
                    numbers = [
                        c.value for c in sides if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
                    ]
                    for name in names:
                        anchors.setdefault(name, []).extend(numbers)
        return anchors

    def evaluate(self, values: dict) -> Case:
        """Decide a case. Criteria are read in order; the first undetermined one asks for its first missing field,
        the first failing required or firing exclusion criterion denies, and a case passing every criterion is approved."""
        for criterion in self.criteria:
            try:
                holds = evaluate_predicate(criterion.predicate, values, self.field_by_name)
            except Undetermined:
                missing = sorted(name for name in self._referenced[criterion.id] if values.get(name) is None)
                return Case(values, "needs_info", criterion.id, missing[0])
            failed = (not holds) if criterion.kind == "required" else holds
            if failed:
                return Case(values, "deny", criterion.id)
        return Case(values, "approve")

    def to_dict(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "title": self.title,
            "source_url": self.source_url,
            "domain": self.domain,
            "text": self.text,
            "scope": self.scope,
            "notes": self.notes,
            "fields": [
                {
                    "name": f.name,
                    "type": f.type,
                    "description": f.description,
                    "enum_values": list(f.enum_values),
                    "unit": f.unit,
                }
                for f in self.fields
            ],
            "criteria": [
                {"id": c.id, "text": c.text, "predicate": c.predicate, "kind": c.kind} for c in self.criteria
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PolicySpec":
        return cls(
            policy_id=data["policy_id"],
            title=data["title"],
            source_url=data.get("source_url", ""),
            domain=data.get("domain", ""),
            text=data["text"],
            scope=data.get("scope", ""),
            notes=data.get("notes", ""),
            fields=[
                Field(
                    f["name"],
                    f["type"],
                    f.get("description", ""),
                    tuple(f.get("enum_values") or ()),
                    f.get("unit", ""),
                )
                for f in data["fields"]
            ],
            criteria=[
                Criterion(c["id"], c["text"], c["predicate"], c.get("kind", "required")) for c in data["criteria"]
            ],
        )


def referenced_fields(predicate: str) -> set[str]:
    try:
        tree = ast.parse(predicate, mode="eval")
    except SyntaxError as e:
        raise SpecError(f"predicate {predicate!r} does not parse: {e.msg}") from None
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def validate_syntax(predicate: str) -> None:
    """Raises SpecError on any construct outside the predicate language: comparisons, and/or/not, literals, tuples."""
    for node in ast.walk(ast.parse(predicate, mode="eval")):
        if not isinstance(node, _ALLOWED_NODES):
            raise SpecError(f"predicate {predicate!r} uses unsupported syntax {type(node).__name__}")


def evaluate_predicate(predicate: str, values: dict, fields: dict[str, Field]) -> bool:
    """Evaluate a predicate over the case's values with three-valued logic. Raises SpecError when the result is
    undetermined, that is when a field the outcome depends on is missing."""
    tree = ast.parse(predicate, mode="eval")
    result = _eval(tree.body, values, fields)
    if isinstance(result, Missing):
        raise Undetermined(predicate)
    return bool(result)


def _eval(node: ast.AST, values: dict, fields: dict[str, Field]):
    if isinstance(node, ast.BoolOp):
        results = [_eval(v, values, fields) for v in node.values]
        decisive, neutral = (False, True) if isinstance(node.op, ast.And) else (True, False)
        if any(r is decisive for r in results):
            return decisive
        if any(isinstance(r, Missing) for r in results):
            return MISSING
        return neutral
    if isinstance(node, ast.UnaryOp):
        inner = _eval(node.operand, values, fields)
        if isinstance(inner, Missing):
            return MISSING
        return (not inner) if isinstance(node.op, ast.Not) else -inner
    if isinstance(node, ast.Compare):
        left = _eval(node.left, values, fields)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval(comparator, values, fields)
            if isinstance(left, Missing) or isinstance(right, Missing):
                return MISSING
            if isinstance(op, ast.In):
                ok = left in right
            elif isinstance(op, ast.NotIn):
                ok = left not in right
            elif type(op) in _COMPARE:
                ok = _COMPARE[type(op)](left, right)
            else:
                raise SpecError(f"unsupported comparison {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Name):
        if node.id not in fields:
            raise SpecError(f"unknown field {node.id!r}")
        value = values.get(node.id, MISSING)
        return MISSING if value is None else value
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_eval(e, values, fields) for e in node.elts)
    raise SpecError(f"unsupported syntax {type(node).__name__} in predicate")


def generate_cases(spec: PolicySpec, rng: random.Random, per_decision: int = 4) -> list[Case]:
    """Draw labeled cases: `per_decision` approvals, denials spread over the criteria, needs_info cases that each
    omit one field a criterion reads while every earlier criterion holds, and `order` cases where a missing field
    and a failing criterion compete so the stated order decides. Raises SpecError when no approval is found."""
    approvals = _draw(spec, rng, lambda c: c.decision == "approve", per_decision, attempts=2000)
    if not approvals:
        raise SpecError("no case satisfies every criterion: the predicates may contradict each other")
    denials = []
    for criterion in spec.criteria:
        denials += _draw(
            spec, rng, lambda c, k=criterion.id: c.decision == "deny" and c.criterion == k, 1, attempts=200
        )
    while len(denials) < per_decision:
        more = _draw(spec, rng, lambda c: c.decision == "deny", per_decision - len(denials), attempts=200)
        if not more:
            break
        denials += more
    needs_info = []
    for base in approvals:
        for criterion in spec.criteria:
            for name in sorted(spec._referenced[criterion.id]):
                values = {k: v for k, v in base.values.items() if k != name}
                case = spec.evaluate(values)
                if case.decision == "needs_info" and case.missing_field == name:
                    needs_info.append(case)
    rng.shuffle(needs_info)
    order = _order_cases(spec, approvals, rng, per_decision)
    return approvals + denials[:per_decision] + needs_info[:per_decision] + order


def _order_cases(spec: PolicySpec, approvals: list[Case], rng: random.Random, count: int) -> list[Case]:
    """From an approval, drop a field one criterion reads and make another criterion fail; the label follows the
    decision order: needs_info when the missing field comes first, deny when the failing criterion does."""
    cases = []
    seen = set()
    if len(spec.criteria) < 2:
        return cases
    for _ in range(count * 40):
        base = rng.choice(approvals)
        first, second = rng.sample(spec.criteria, 2)
        missing = rng.choice(sorted(spec._referenced[first.id]))
        values = dict(base.values)
        for name in spec._referenced[second.id] - {missing}:
            values[name] = draw_value(spec.field_by_name[name], rng, spec.anchors.get(name, ()))
        del values[missing]
        case = spec.evaluate(values)
        key = tuple(sorted((k, str(v)) for k, v in values.items()))
        competing = (
            case.decision == "needs_info" and case.missing_field == missing and _fails(spec, second, values)
        ) or (case.decision == "deny" and case.criterion == second.id)
        if competing and key not in seen:
            seen.add(key)
            cases.append(Case(values, case.decision, case.criterion, case.missing_field, kind="order"))
            if len(cases) == count:
                break
    return cases


def _fails(spec: PolicySpec, criterion: Criterion, values: dict) -> bool:
    try:
        holds = evaluate_predicate(criterion.predicate, values, spec.field_by_name)
    except Undetermined:
        return False
    return (not holds) if criterion.kind == "required" else holds


def _draw(spec: PolicySpec, rng: random.Random, accept, count: int, attempts: int) -> list[Case]:
    found = []
    seen = set()
    for _ in range(attempts):
        values = {f.name: draw_value(f, rng, spec.anchors.get(f.name, ())) for f in spec.fields}
        case = spec.evaluate(values)
        key = tuple(sorted((k, str(v)) for k, v in values.items()))
        if accept(case) and key not in seen:
            seen.add(key)
            found.append(case)
            if len(found) == count:
                break
    return found


def draw_value(f: Field, rng: random.Random, anchors=()):
    """A value for the field; a number lands on or just beside one of the thresholds the policy compares it to about
    half the time, so cases probe the boundary rather than values far from it."""
    if f.type == "bool":
        return rng.random() < 0.5
    if f.type == "number":
        if anchors and rng.random() < 0.6:
            anchor = rng.choice(list(anchors))
            offset = rng.choice([0, 0, 0.5, 1, 2, -0.5, -1, -2])
            value = anchor + offset
            return int(value) if float(value).is_integer() else round(value, 1)
        if anchors:
            low, high = min(anchors) * 0.5, max(anchors) * 1.5 + 1
            value = rng.uniform(low, high)
            return round(value) if all(float(a).is_integer() for a in anchors) else round(value, 1)
        return rng.choice(
            [
                rng.randint(*_NUMBER_RANGE),
                round(rng.uniform(*_NUMBER_RANGE), 1),
                rng.randint(0, 12),
                rng.randint(0, 40),
            ]
        )
    if f.type == "enum":
        return rng.choice(f.enum_values)
    if f.type == "date":
        return (date(2026, 1, 1) + timedelta(days=rng.randint(-720, 330))).isoformat()
    return rng.choice(["yes", "no", "documented", "not documented", "pending", "n/a"])
