"""Compare the Python matchers with their Rust versions, including conversion.

    python benches/bench.py
"""
import timeit

import omnimatch
import omnimatch_native
from omnimatch import Arity, CustomConstraint, FreeOf, NamedAtom, Operation, Pattern, Wildcard

f = Operation.new('f', Arity.variadic)
g = Operation.new('g', Arity.binary)
add = Operation.new('add', Arity.variadic, associative=True, commutative=True, one_identity=True)
mul = Operation.new('mul', Arity.variadic, associative=True, commutative=True, one_identity=True)
atoms = [NamedAtom('a{}'.format(i)) for i in range(20)]
x_, y_, z_ = map(Wildcard.dot, 'xyz')
rest = Wildcard.star('rest')

big = f(*(g(a, f(b, a)) for a in atoms for b in atoms[:10]))
CASES = {
    'small syntactic': (g(atoms[0], atoms[1]), [Pattern(g(x_, y_))]),
    'large subject, trivial pattern': (big, [Pattern(f(x_, rest))]),
    'sequence wildcards': (f(*atoms), [Pattern(f(rest, x_, Wildcard.star('s'), y_, Wildcard.star('t')))]),
    'commutative': (
        add(*(mul(a, b) for a, b in zip(atoms[:5], atoms[1:]))), [Pattern(add(mul(x_, y_), mul(y_, z_), rest))]),
    '100 patterns': (g(atoms[3], f(atoms[4], atoms[5])), [Pattern(g(a, f(x_, b))) for a in atoms[:10] for b in atoms[:10]]),
    'Python constraint': (
        f(*atoms), [Pattern(f(rest, x_, Wildcard.star('s')), CustomConstraint(lambda x: x.name > 'a5'))]),
    'wrapped numbers': (f(*range(20)), [Pattern(f(rest, x_, 7, Wildcard.star('s')))]),
    'FreeOf constraint': (f(*atoms), [Pattern(f(rest, x_, Wildcard.star('s')), FreeOf('x', 'a5'))]),
}


def best(function):
    timer = timeit.Timer(function)
    number = max(1, int(0.05 / max(timer.timeit(1), 1e-6)))
    return min(timer.repeat(5, number)) / number * 1e6


print('{:32}{:>12}{:>12}{:>9}'.format('µs per call', 'Python', 'Rust', 'speedup'))
for name, (subject, patterns) in CASES.items():
    rows = [('many-to-one', *(m.ManyToOneMatcher(*patterns).match for m in (omnimatch, omnimatch_native)))]
    if len(patterns) == 1:
        rows.insert(0, ('one-to-one', *(lambda s, m=m: m.match(s, patterns[0]) for m in (omnimatch, omnimatch_native))))
    print(name)
    for kind, python, rust in rows:
        assert len(list(python(subject))) == len(list(rust(subject)))
        p, r = best(lambda: list(python(subject))), best(lambda: list(rust(subject)))
        print('  {:30}{:12.1f}{:12.1f}{:8.1f}x'.format(kind, p, r, p / r))
