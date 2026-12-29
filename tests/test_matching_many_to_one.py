# -*- coding: utf-8 -*-
import random

import pytest
from multiset import Multiset

from omnimatch.expressions.constraints import CustomConstraint
from omnimatch.expressions.expressions import NamedAtom, Pattern, Operation, Arity, Wildcard
from omnimatch.matching.many_to_one import ManyToOneMatcher
from omnimatch.matching.one_to_one import match
from .common import *
from .utils import MockConstraint


def test_add_duplicate_pattern():
    pattern = Pattern(f(a))
    matcher = ManyToOneMatcher()

    matcher.add(pattern)
    matcher.add(pattern)

    assert len(matcher.patterns) == 1


def test_add_duplicate_pattern_with_different_constraint():
    pattern1 = Pattern(f(a))
    pattern2 = Pattern(f(a), MockConstraint(False))
    matcher = ManyToOneMatcher()

    matcher.add(pattern1)
    matcher.add(pattern2)

    assert len(matcher.patterns) == 2


def test_different_constraints():
    c1 = CustomConstraint(lambda x: len(str(x)) > 1)
    c2 = CustomConstraint(lambda x: len(str(x)) == 1)
    pattern1 = Pattern(f(x_), c1)
    pattern2 = Pattern(f(x_), c2)
    pattern3 = Pattern(f(x_, b), c1)
    pattern4 = Pattern(f(x_, b), c2)
    matcher = ManyToOneMatcher(pattern1, pattern2, pattern3, pattern4)

    subject = f(a)
    results = list(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern2
    assert results[0][1] == {'x': a}

    subject = f(NamedAtom('longer'), b)
    results = sorted(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern3
    assert results[0][1] == {'x': NamedAtom('longer')}


def test_different_constraints_with_match_on_operation():
    c1 = CustomConstraint(lambda x: len(str(x)) > 1)
    c2 = CustomConstraint(lambda x: len(str(x)) == 1)
    pattern1 = Pattern(f(x_), c1)
    pattern2 = Pattern(f(x_), c2)
    pattern3 = Pattern(f(x_, b), c1)
    pattern4 = Pattern(f(x_, b), c2)
    matcher = ManyToOneMatcher(pattern1, pattern2, pattern3, pattern4)

    subject = f(a)
    results = list(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern2
    assert results[0][1] == {'x': a}

    subject = f(NamedAtom('longer'), b)
    results = sorted(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern3
    assert results[0][1] == {'x': NamedAtom('longer')}


def test_different_constraints_no_match_on_operation():
    c1 = CustomConstraint(lambda x: x == a)
    c2 = CustomConstraint(lambda x: x == b)
    pattern1 = Pattern(f(x_), c1)
    pattern2 = Pattern(f(x_), c2)
    matcher = ManyToOneMatcher(pattern1, pattern2)

    subject = f(c)
    results = list(matcher.match(subject))
    assert len(results) == 0


def test_different_constraints_on_commutative_operation():
    c1 = CustomConstraint(lambda x: len(str(x)) > 1)
    c2 = CustomConstraint(lambda x: len(str(x)) == 1)
    pattern1 = Pattern(f_c(x_), c1)
    pattern2 = Pattern(f_c(x_), c2)
    pattern3 = Pattern(f_c(x_, b), c1)
    pattern4 = Pattern(f_c(x_, b), c2)
    matcher = ManyToOneMatcher(pattern1, pattern2, pattern3, pattern4)

    subject = f_c(a)
    results = list(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern2
    assert results[0][1] == {'x': a}

    subject = f_c(NamedAtom('longer'), b)
    results = sorted(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern3
    assert results[0][1] == {'x': NamedAtom('longer')}

    subject = f_c(a, b)
    results = list(matcher.match(subject))
    assert len(results) == 1
    assert results[0][0] == pattern4
    assert results[0][1] == {'x': a}


@pytest.mark.parametrize('c1', [True, False])
@pytest.mark.parametrize('c2', [True, False])
def test_different_pattern_same_constraint(c1, c2):
    constr1 = CustomConstraint(lambda x: c1)
    constr2 = CustomConstraint(lambda x: c2)
    constr3 = CustomConstraint(lambda x: True)
    patterns = [
        Pattern(f2(x_, a), constr3),
        Pattern(f(a, a, x_), constr3),
        Pattern(f(a, x_), constr1),
        Pattern(f(x_, a), constr2),
        Pattern(f(a, x_, b), constr1),
        Pattern(f(x_, a, b), constr1),
    ]
    subject = f(a, a)

    matcher = ManyToOneMatcher(*patterns)
    results = list(matcher.match(subject))

    assert len(results) == int(c1) + int(c2)


def test_same_commutative_but_different_pattern():
    pattern1 = Pattern(f(f_c(x_), a))
    pattern2 = Pattern(f(f_c(x_), b))
    matcher = ManyToOneMatcher(pattern1, pattern2)

    subject = f(f_c(a), a)
    result = list(matcher.match(subject))
    assert result == [(pattern1, {'x': a})]

    subject = f(f_c(a), b)
    result = list(matcher.match(subject))
    assert result == [(pattern2, {'x': a})]


def test_grouped():
    pattern1 = Pattern(a, MockConstraint(True))
    pattern2 = Pattern(a, MockConstraint(True))
    pattern3 = Pattern(x_, MockConstraint(True))
    matcher = ManyToOneMatcher(pattern1, pattern2, pattern3)

    result = [[p for p, _ in ps] for ps in matcher.match(a).grouped()]

    assert len(result) == 2
    for res in result:
        if len(res) == 2:
            assert pattern1 in res
            assert pattern2 in res
        elif len(res) == 1:
            assert pattern3 in res
        else:
            assert False, "Wrong number of grouped matches"


def test_same_pattern_different_label():
    pattern = Pattern(a)
    matcher = ManyToOneMatcher()
    matcher.add(pattern, 42)
    matcher.add(pattern, 23)

    result = sorted((l, sorted(map(tuple, s.items()))) for l, s in matcher.match(a))

    assert result == [(23, []), (42, [])]


def test_different_pattern_same_label():
    matcher = ManyToOneMatcher()
    matcher.add(Pattern(a), 42)
    matcher.add(Pattern(x_), 42)

    result = sorted((l, sorted(map(tuple, s.items()))) for l, s in matcher.match(a))

    assert result == [(42, []), (42, [('x', a)])]


def test_different_pattern_different_label():
    matcher = ManyToOneMatcher()
    matcher.add(Pattern(a), 42)
    matcher.add(Pattern(x_), 23)

    result = sorted((l, sorted(map(tuple, s.items()))) for l, s in matcher.match(a))

    assert result == [(23, [('x', a)]), (42, [])]


def test_one_identity_optional_commutativity():
    Int = Operation.new('Int', Arity.binary)
    Add = Operation.new('+', Arity.variadic, infix=True, associative=True, commutative=True, one_identity=True)
    Mul = Operation.new('*', Arity.variadic, infix=True, associative=True, commutative=True, one_identity=True)
    Pow = Operation.new('^', Arity.binary, infix=True)

    class Integer(NamedAtom):
        def __init__(self, value):
            super().__init__(str(value))

    i0 = Integer(0)
    i1 = Integer(1)
    i2 = Integer(2)

    x_, m_, a_ = map(Wildcard.dot, 'xma')
    x, m = map(NamedAtom, 'xm')
    a0_ = Wildcard.optional('a', i0)
    b1_ = Wildcard.optional('b', i1)
    c0_ = Wildcard.optional('c', i0)
    d1_ = Wildcard.optional('d', i1)
    m1_ = Wildcard.optional('m', i1)
    n1_ = Wildcard.optional('n', i1)

    pattern22 = Pattern(Int(Mul(Pow(Add(a0_, Mul(b1_, x_)), m1_), Pow(Add(c0_, Mul(d1_, x_)), n1_)), x_))
    pattern23 = Pattern(Int(Mul(Pow(Add(a_, Mul(b1_, x_)), m1_), Pow(Add(c0_, Mul(d1_, x_)), n1_)), x_))

    matcher = ManyToOneMatcher()
    matcher.add(pattern22, 22)
    matcher.add(pattern23, 23)

    subject = Int(Mul(Pow(Add(Mul(b, x), a), i2), Pow(x, i2)), x)

    result = sorted((l, sorted(map(tuple, s.items()))) for l, s in matcher.match(subject))

    assert result == [
        (22, [('a', i0), ('b', i1), ('c', a), ('d', b), ('m', i2), ('n', i2), ('x', x)]),
        (22, [('a', a), ('b', b), ('c', i0), ('d', i1), ('m', i2), ('n', i2), ('x', x)]),
        (23, [('a', a), ('b', b), ('c', i0), ('d', i1), ('m', i2), ('n', i2), ('x', x)]),
    ]


from .test_matching import PARAM_MATCHES, PARAM_PATTERNS

@pytest.mark.parametrize('subject, patterns', PARAM_PATTERNS.items())
def test_many_to_one(subject, patterns):
    patterns = [Pattern(p) for p in patterns]
    matcher = ManyToOneMatcher(*patterns)
    matches = list(matcher.match(subject))

    for pattern in patterns:
        expected_matches = PARAM_MATCHES[subject, pattern.expression]
        for expected_match in expected_matches:
            assert (pattern, expected_match) in matches, "Subject {!s} and pattern {!s} did not yield the match {!s} but were supposed to".format(
                subject, pattern, expected_match
            )
            while (pattern, expected_match) in matches:
                matches.remove((pattern, expected_match))

    assert matches == [], "Subject {!s} and pattern {!s} yielded unexpected matches".format(
        subject, pattern
    )


@pytest.mark.parametrize('patterns', [
    # plain (non-commutative) automaton
    [Pattern(f(a)), Pattern(f(a, b)), Pattern(f(x_))],
    # a commutative head puts a CommutativeMatcher on a state, which is the path
    # that draws the "Sub Matcher" boxes
    [Pattern(f_c(a, b)), Pattern(f_c(a, x_)), Pattern(f(f_c(a, b), x_))],
])
def test_as_graph_renders(patterns):
    """`as_graph` must stay in step with the matcher's internals.

    It is presentation-only code, so nothing else exercises it; it silently broke
    once already when `CommutativeMatcher.patterns` values became `_PatternValue`
    objects and the drawing code was still tuple-unpacking them.
    """
    graphviz = pytest.importorskip('graphviz')

    matcher = ManyToOneMatcher(*patterns)
    graph = matcher.as_graph()

    assert isinstance(graph, graphviz.Digraph)
    # force the DOT body to be generated -- node/edge labels are built lazily
    assert 'digraph' in graph.source


def _named(head, *operands, name):
    return head(*operands, variable_name=name)


@pytest.mark.parametrize(
    '   pattern,                                                subject,                        expected',
    [
        # A named commutative subexpression is bound in addition to its operands.
        (f(_named(f_c, a, b, name='y')),                       f(f_c(a, b)),                   [{'y': f_c(a, b)}]),
        (f(_named(f_c, a, x_, name='y')),                      f(f_c(b, a)),                   [{'x': b, 'y': f_c(a, b)}]),
        (f(_named(f_c, a, x_, name='y'), b),                   f(f_c(a, c), b),                [{'x': c, 'y': f_c(a, c)}]),
        (f(_named(f_c, a, x_, name='y')),                      f(f_c(b, c)),                   []),
        # Top level.
        (_named(f_c, a, x_, name='y'),                         f_c(a, b),                      [{'x': b, 'y': f_c(a, b)}]),
        # Nested in another commutative operation.
        (f_c(_named(f2_c, a, x_, name='y'), b),                f_c(b, f2_c(c, a)),             [{'x': c, 'y': f2_c(a, c)}]),
        # The bound value must agree with other occurrences of the variable.
        (f(_named(f_c, a, b, name='y'), y_),                   f(f_c(a, b), f_c(a, b)),        [{'y': f_c(a, b)}]),
        (f(_named(f_c, a, b, name='y'), y_),                   f(f_c(a, b), a),                []),
        (f(y_, _named(f_c, a, b, name='y')),                   f(a, f_c(a, b)),                []),
    ]
)
def test_named_commutative_operation_is_bound(pattern, subject, expected):
    pattern = Pattern(pattern)
    one_to_one = list(match(subject, pattern))
    many_to_one = [s for _, s in ManyToOneMatcher(pattern).match(subject)]
    assert one_to_one == expected
    assert many_to_one == expected


def test_constraint_on_named_commutative_operation():
    only_ab = CustomConstraint(lambda y: y == f_c(a, b))
    pattern1 = Pattern(f(_named(f_c, a, x_, name='y')), only_ab)
    pattern2 = Pattern(f(_named(f_c, a, x_, name='y')))
    matcher = ManyToOneMatcher(pattern1, pattern2)

    results = sorted((str(p), s) for p, s in matcher.match(f(f_c(a, b))))
    assert [s for _, s in results] == [{'x': b, 'y': f_c(a, b)}] * 2

    results = list(matcher.match(f(f_c(a, c))))
    assert len(results) == 1
    assert results[0][0] == pattern2
    assert results[0][1] == {'x': c, 'y': f_c(a, c)}


def test_same_commutative_operation_named_and_unnamed():
    pattern1 = Pattern(f(_named(f_c, a, x_, name='y')))
    pattern2 = Pattern(f(f_c(a, x_)))
    matcher = ManyToOneMatcher(pattern1, pattern2)
    results = {p: s for p, s in matcher.match(f(f_c(a, b)))}
    assert results == {pattern1: {'x': b, 'y': f_c(a, b)}, pattern2: {'x': b}}


@pytest.mark.parametrize('first, second, subject, expected', [
    (f_c(a, x_),            f_c(b, x_),             f_c(a, b),              {'x': a}),
    (f_c(a, x_),            f_c(b, x___),           f_c(a, b),              {'x': Multiset([a])}),
    (f_ac(a, x_),           f_ac(b, x_),            f_ac(a, b),             {'x': a}),
    (f_c(f_c(a, x_), c),    f_c(f_c(b, x_), c),     f_c(f_c(a, b), c),      {'x': a}),
    (f(f_c(a, x_)),         f(f_c(b, x_)),          f(f_c(a, b)),           {'x': a}),
    (f_c(a, oa_),           f_c(b, o2b_),           f_c(b),                 {'o2': b}),
])  # yapf: disable
def test_add_after_match(first, second, subject, expected):
    """The operand matches cached by commutative matchers have to include patterns added later."""
    matcher = ManyToOneMatcher(Pattern(first))
    list(matcher.match(subject))
    matcher.add(Pattern(second), 'second')
    assert [s for label, s in matcher.match(subject) if label == 'second'] == [expected]


@pytest.mark.parametrize('seed', range(5))
def test_add_between_matches_is_like_a_new_matcher(seed):
    rng = random.Random(seed)

    def expression(depth, leaves):
        if depth == 0 or rng.random() < 0.3:
            return rng.choice(leaves)
        return rng.choice([f, f_c, f_ac])(*(expression(depth - 1, leaves) for _ in range(rng.randint(1, 3))))

    def matches(matcher, subject):
        return sorted((label, sorted((k, str(v)) for k, v in s.items())) for label, s in matcher.match(subject))

    for _ in range(20):
        subjects = [f_c(a, b), f_ac(a, b)] + [expression(3, [a, b]) for _ in range(4)]
        patterns = [Pattern(expression(2, [a, b, x_, y_, z___])) for _ in range(6)]
        reused = ManyToOneMatcher()
        for count, pattern in enumerate(patterns, 1):
            reused.add(pattern, count)
            new = ManyToOneMatcher()
            for label, p in enumerate(patterns[:count], 1):
                new.add(p, label)
            for subject in subjects:
                assert matches(reused, subject) == matches(new, subject)


@pytest.mark.parametrize('pattern, subject, expected', [
    (f_c(f(x_), b),             f_c(f(a), b),           {'x': a}),
    (f_ac(f(x_), b),            f_ac(f(a), b),          {'x': a}),
    (f_c(f_c(f(x_), b), c),     f_c(f_c(f(a), b), c),   {'x': a}),
    (f_c(a, Wildcard.optional('x', b)), f_c(a),         {'x': b}),
])  # yapf: disable
def test_match_after_exception_in_constraint(pattern, subject, expected):
    """Operand matches interrupted by an exception must not stay in the cache."""
    failing = True

    def constraint(x):
        if failing:
            raise KeyError('test')
        return True

    matcher = ManyToOneMatcher(Pattern(pattern, CustomConstraint(constraint)))
    for _ in range(2):
        with pytest.raises(KeyError):
            list(matcher.match(subject))
    failing = False
    for _ in range(2):
        assert [s for _, s in matcher.match(subject)] == [expected]
