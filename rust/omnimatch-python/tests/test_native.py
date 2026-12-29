"""Tests of what is specific to the bindings.

The matching semantics are covered by the main test suite (`tests/` in the
repository root), which also runs its tables through `omnimatch_native`.
"""
import random
import threading

import pytest
from multiset import Multiset

import omnimatch
import omnimatch_native as native
from omnimatch import (
    Arity, Constraint, CustomConstraint, EqualVariablesConstraint, FreeOf, NamedAtom, Operation, Pattern, Substitution,
    SymbolWrapper, Wildcard
)
from omnimatch.expressions.expressions import WildcardOperationHead

f = Operation.new('f', Arity.variadic)
f_i = Operation.new('f_i', Arity.variadic, one_identity=True)
f_a = Operation.new('f_a', Arity.variadic, associative=True)
f_c = Operation.new('f_c', Arity.variadic, commutative=True)
f_ac = Operation.new('f_ac', Arity.variadic, associative=True, commutative=True)
a, b, c = map(NamedAtom, 'abc')
x_, y_, z_ = map(Wildcard.dot, 'xyz')
x__, y___ = Wildcard.plus('x'), Wildcard.star('y')


def one_to_one(subject, pattern):
    return list(native.match(subject, pattern))


def many_to_one(subject, pattern):
    return [s for _, s in native.ManyToOneMatcher(pattern).match(subject)]


both = pytest.mark.parametrize('match', [one_to_one, many_to_one])


# ── results ──

@both
def test_result_types(match):
    [subst] = match(f(a, b, c), Pattern(f(x_, y___)))
    assert type(subst) is Substitution
    assert subst == {'x': a, 'y': (b, c)}
    [subst] = match(f_c(a, b, b), Pattern(f_c(a, x__)))
    assert type(subst['x']) is Multiset
    assert subst == {'x': Multiset([b, b])}


@both
def test_results_are_the_subjects_objects(match):
    class Special(NamedAtom):
        pass

    atom, operation = Special('s'), f(a, b)
    [subst] = match(f(atom, operation), Pattern(f(x_, y_)))
    assert subst['x'] is atom
    assert subst['y'] is operation


@both
def test_new_operation_uses_the_original_head_and_operands(match):
    operand = f(a)
    found = match(f_a(a, operand, c), Pattern(f_a(x_, y_)))
    assert {'x': f_a(a, operand), 'y': c} in found
    x = next(s['x'] for s in found if s['y'] == c)
    assert x.head is f_a
    assert x.operands[1] is operand


@both
def test_default_value(match):
    default = f(b)
    [subst] = match(f_i(a), Pattern(f_i(a, Wildcard.optional('o', default))))
    assert subst['o'] is default


@both
def test_wildcard_head(match):
    head = WildcardOperationHead(name='any', variable_name='F')
    [subst] = match(f(a), Pattern(Operation(head, x_)))
    assert subst == {'F': SymbolWrapper(f), 'x': a}
    assert subst['F'].value is f


def test_first_match_and_is_match():
    subject, pattern, other = f(a, b), Pattern(f(x_, b)), Pattern(f(b, x_))
    assert native.first_match(subject, pattern) == {'x': a}
    assert native.first_match(subject, other) is None
    assert native.is_match(subject, pattern) and not native.is_match(subject, other)
    matcher = native.ManyToOneMatcher(pattern)
    assert matcher.first_match(subject) == (pattern, {'x': a})
    assert matcher.first_match(f(a, a)) is None
    assert matcher.is_match(subject) and not matcher.is_match(f(a, a))


def test_match_anywhere():
    subject, pattern = f(a, f(a, b), b), Pattern(f(x_, b))
    assert list(native.match_anywhere(subject, pattern)) == [({'x': a}, (1,))]
    assert list(native.match_anywhere(subject, pattern)) == list(omnimatch.match_anywhere(subject, pattern))


def test_labels():
    pattern = Pattern(f(x_))
    matcher = native.ManyToOneMatcher()
    label = ['unhashable']
    for l in (None, None, label, ['unhashable']):
        matcher.add(pattern, l)
    assert len(matcher) == 2
    labels = [l for l, _ in matcher.match(f(a))]
    assert any(l is pattern for l in labels) and any(l is label for l in labels)


def test_equal_patterns_with_equal_constraints_are_added_once():
    def positive(x):
        return True

    matcher = native.ManyToOneMatcher(*(Pattern(f(x_), CustomConstraint(positive)) for _ in range(3)))
    assert len(matcher) == 1
    matcher.add(Pattern(f(x_), CustomConstraint(lambda x: True)))
    assert len(matcher) == 2


def test_add_after_match():
    matcher = native.ManyToOneMatcher(Pattern(f_c(a, x_)))
    assert len(list(matcher.match(f_c(a, b)))) == 1
    matcher.add(Pattern(f_c(b, x_)))
    assert len(list(matcher.match(f_c(a, b)))) == 2


# ── wrapped Python objects ──

class Value:
    """Like a SymPy symbol: objects with the same name may differ."""
    def __init__(self, name, key):
        self.name, self.key = name, key

    def __eq__(self, other):
        return isinstance(other, Value) and self.key == other.key

    def __hash__(self):
        return hash(self.key)


class Unhashable(Value):
    __hash__ = None


@both
@pytest.mark.parametrize('value', [2, 'text', Value('v', 1), Unhashable('v', 1), [1, 2]])
def test_wrapped_objects(match, value):
    subject = f(SymbolWrapper(value), b)
    [subst] = match(subject, Pattern(f(x_, b)))
    assert subst['x'] is subject.operands[0]
    name = subject.operands[0].name
    for constant in (NamedAtom(name), SymbolWrapper(value)):
        assert match(subject, Pattern(f(constant, x_))) == [{'x': b}]
        assert match(f_c(*subject.operands), Pattern(f_c(constant, x_))) == [{'x': b}]
        assert match(f(NamedAtom(name), b), Pattern(f(constant, x_))) == [{'x': b}]
    assert match(f(SymbolWrapper(value), SymbolWrapper(value)), Pattern(f(x_, x_))) == [{'x': subject.operands[0]}]


@both
@pytest.mark.parametrize('kind', [Value, Unhashable])
def test_objects_with_the_same_name(match, kind):
    v, w = SymbolWrapper(kind('v', 1)), SymbolWrapper(kind('v', 2))
    assert match(f(v, w), Pattern(f(x_, x_))) == []
    [subst] = match(f(v, w), Pattern(f(x_, y_)))
    assert subst['x'] is v and subst['y'] is w
    found = match(f_c(v, w), Pattern(f_c(x_, y_)))
    assert sorted((s['x'].value.key, s['y'].value.key) for s in found) == [(1, 2), (2, 1)]
    [subst] = match(f_c(v, w), Pattern(f_c(w, x_)))
    assert subst['x'] is v


def test_cached_matches_distinguish_objects_with_the_same_name():
    matcher = native.ManyToOneMatcher(Pattern(f_c(f(x_), b), CustomConstraint(lambda x: x.value.key > 0)))
    for key in (1, -1, 2, -2, 1):
        value = SymbolWrapper(Value('v', key))
        found = [s for _, s in matcher.match(f_c(f(value), b))]
        assert len(found) == (key > 0)
        assert all(s['x'] is value for s in found)
        if key == 2:
            matcher.clear()


def test_object_in_a_pattern_added_after_a_match():
    matcher = native.ManyToOneMatcher(Pattern(f_c(x_, b)))
    v = SymbolWrapper(Value('v', 1))
    for _ in range(2):
        assert matcher.is_match(f_c(v, b))
        matcher.add(Pattern(f_c(v, x_)), 'v')
        assert [s for l, s in matcher.match(f_c(v, b)) if l == 'v'] == [{'x': b}]
        matcher.clear()
    assert not any(l == 'v' for l, _ in matcher.match(f_c(SymbolWrapper(Value('v', 2)), b)))


def test_many_objects():
    """More than a matcher remembers between calls."""
    matcher = native.ManyToOneMatcher(Pattern(f_c(x_, 0)))
    for start in range(0, 240_000, 40_000):
        subject = f_c(f(*range(start, start + 40_000)), 0)
        [(_, subst)] = matcher.match(subject)
        assert subst['x'].operands[0].value == start


def test_exception_when_comparing_objects():
    class Incomparable(list):
        def __eq__(self, other):
            raise Failing

    subject = f(Incomparable(), Incomparable())
    with pytest.raises(Failing):
        native.match(subject, Pattern(f(x_, y_)))


# ── constraints ──

@pytest.mark.parametrize('rename', [True, False])
def test_constraint_sees_original_names(rename):
    seen = []

    class Recorder(Constraint):
        def __init__(self, *names):
            super().__init__()
            self._names = frozenset(names)

        variables = property(lambda self: self._names)
        __hash__ = object.__hash__

        def __eq__(self, other):
            return self is other

        def __call__(self, subst):
            assert type(subst) is Substitution
            seen.append(dict(subst))
            return True

    # the same constraint on differently named and placed variables
    recorder = Recorder('x')
    matcher = native.ManyToOneMatcher(
        Pattern(f(x_, y_), recorder), Pattern(f(y_, x_), recorder), Pattern(f(x_, y_), Recorder()), rename=rename)
    assert len(list(matcher.match(f(a, b)))) == 3
    assert {s['x'] for s in seen} == {a, b}
    assert {'x': a, 'y': b} in seen  # the global constraint gets the whole match


@both
@pytest.mark.parametrize('constraint, count', [
    (EqualVariablesConstraint('x', 'y'), 1),
    (FreeOf('x', 'a'), 1),
    (FreeOf(['x', 'y'], 'a'), 0),
    (CustomConstraint(lambda x: x.name == 'a'), 1),
    (CustomConstraint(lambda y, x: x < y), 1),
    (CustomConstraint(lambda: False), 0),
])
def test_constraints(match, constraint, count):
    pattern = Pattern(f(x_, y_), constraint)
    subjects = [f(a, a)] if isinstance(constraint, EqualVariablesConstraint) else [f(a, b), f(b, a)]
    assert sum(len(match(s, pattern)) for s in subjects) == count


class Failing(Exception):
    pass


@both
@pytest.mark.parametrize('h', [f, f_c])
def test_exception_in_constraint_propagates(match, h):
    def fail(x):
        raise Failing

    with pytest.raises(Failing):
        match(h(a, b), Pattern(h(x_, b), CustomConstraint(fail)))
    assert match(h(a, b), Pattern(h(x_, b))) == [{'x': a}]


def test_matcher_works_after_an_exception():
    """The operand matches cached during the failed call must not be reused."""
    failing = True

    def fail(x):
        if failing:
            raise Failing
        return True

    matcher = native.ManyToOneMatcher(Pattern(f_c(f(x_), b), CustomConstraint(fail)))
    subject = f_c(f(a), b)
    with pytest.raises(Failing):
        matcher.match(subject)
    failing = False
    assert [s for _, s in matcher.match(subject)] == [{'x': a}]


def test_constraint_may_use_other_matchers():
    inner = native.ManyToOneMatcher(Pattern(f(a, y_)))
    pattern = Pattern(f(x_, b), CustomConstraint(lambda x: inner.is_match(x) and native.is_match(x, Pattern(f(x__)))))
    assert one_to_one(f(f(a, c), b), pattern) == [{'x': f(a, c)}]
    assert many_to_one(f(f(a, c), b), pattern) == [{'x': f(a, c)}]
    assert many_to_one(f(f(b, c), b), pattern) == []


def test_constraint_may_not_use_its_own_matcher():
    matcher = native.ManyToOneMatcher()
    matcher.add(Pattern(f(x_), CustomConstraint(lambda x: matcher.is_match(x))))
    with pytest.raises(RuntimeError, match='in use'):
        matcher.match(f(a))
    assert len(matcher) == 1


def test_threads():
    def check(x):
        return sum(range(200)) > 0 and x != c

    matcher = native.ManyToOneMatcher(Pattern(f_c(f(x_), y_), CustomConstraint(check)))
    errors = []

    def work(seed):
        try:
            for i in range(200):
                atom = NamedAtom('t{}_{}'.format(seed, i))
                assert [s for _, s in matcher.match(f_c(f(atom), b))] == [{'x': atom, 'y': b}]
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads), 'deadlock'
    assert not errors


# ── unsupported input ──

@both
def test_unsupported_expressions(match):
    class Odd(NamedAtom):
        __hash__ = NamedAtom.__hash__

        def __eq__(self, other):
            return self is other

    for subject in (f(Odd('a')), 'a', 1, None):
        with pytest.raises(TypeError):
            match(subject, Pattern(f(x_)))
    with pytest.raises(TypeError):
        match(f(a), f(x_))


def test_unsupported_wildcards():
    pair = Wildcard(2, True)
    assert one_to_one(f(a, b), Pattern(f(pair))) == [{}]
    with pytest.raises(ValueError):
        native.ManyToOneMatcher(Pattern(f(pair)))
    with pytest.raises(ValueError):
        native.match(f_c(a, b), Pattern(f_c(Wildcard(2, True, 'x'))))


def test_subject_must_be_constant():
    with pytest.raises(ValueError):
        native.match(f(x_), Pattern(f(x_)))


def nested(depth, expression, head=f):
    for _ in range(depth):
        expression = Operation(head, expression)
    return expression


@pytest.mark.parametrize('head', [f, f_c])
def test_too_large_input_raises(head):
    """Overflowing the native stack would abort the process."""
    with pytest.raises(RecursionError):
        native.match(nested(100_000, a, head), Pattern(x_))
    for pattern in (Pattern(nested(600, x_, head)), Pattern(f(*[Wildcard.dot()] * 600))):
        with pytest.raises(RecursionError):
            native.match(a, pattern)
        with pytest.raises(RecursionError):
            native.ManyToOneMatcher(pattern)


@both
@pytest.mark.parametrize('head', [f, f_c])
def test_largest_input_fits_a_small_stack(match, head):
    result = []
    old = threading.stack_size(3 << 20)
    try:
        thread = threading.Thread(
            target=lambda: result.extend(match(nested(499, a, head), Pattern(nested(499, x_, head)))))
        thread.start()
    finally:
        threading.stack_size(old)
    thread.join()
    assert result == [{'x': a}]


def test_runaway_recursion_through_constraints():
    def recurse(x):
        return native.is_match(f(a), pattern)

    pattern = Pattern(f(x_), CustomConstraint(recurse))
    with pytest.raises(RecursionError):
        native.is_match(f(a), pattern)
    assert native.is_match(f(a), Pattern(f(x_)))  # the budget was returned


# ── comparison with the Python matchers ──

HEADS = [f, f_i, f_a, f_c, f_ac]


def random_expression(rng, depth, leaves):
    if depth == 0 or rng.random() < 0.4:
        return rng.choice(leaves)
    operands = [random_expression(rng, depth - 1, leaves) for _ in range(rng.randint(1, 3))]
    return rng.choice(HEADS)(*operands)


def as_set(matches):
    return {frozenset((k, tuple(sorted(v)) if isinstance(v, Multiset) else v) for k, v in m.items()) for m in matches}


@pytest.mark.parametrize('seed', range(8))
def test_random_expressions_match_like_python(seed):
    rng = random.Random(seed)
    leaves = [a, b, SymbolWrapper(1), SymbolWrapper(Value('v', 1)), x_, y_, x_, y_, Wildcard.star('s'), Wildcard.plus('p')]
    constraints = [
        CustomConstraint(lambda x: str(x) < 'b'), CustomConstraint(lambda x, y: x != y), FreeOf('y', 'a'),
        EqualVariablesConstraint('x', 'y')
    ]
    found = 0
    v1, v2 = SymbolWrapper(Value('v', 1)), SymbolWrapper(Value('v', 2))
    for _ in range(150):
        patterns = []
        for _ in range(4):
            expression = random_expression(rng, 2, leaves)
            names = {v for v in expression.variables}
            usable = [c for c in constraints if c.variables <= names]
            patterns.append(Pattern(expression, *rng.sample(usable, min(len(usable), rng.randint(0, 1)))))
        python, rust = omnimatch.ManyToOneMatcher(*patterns), native.ManyToOneMatcher(*patterns)
        for _ in range(4):
            subject = random_expression(rng, 3, [a, b, SymbolWrapper(1), v1, v2])
            for pattern in patterns:
                expected = as_set(omnimatch.match(subject, pattern))
                assert as_set(native.match(subject, pattern)) == expected, (str(subject), repr(pattern))
                found += len(expected)
            for pattern in patterns:
                expected = as_set(s for p, s in python.match(subject) if p == pattern)
                actual = as_set(s for p, s in rust.match(subject) if p == pattern)
                assert actual == expected, (str(subject), repr(pattern))
    assert found > 100
