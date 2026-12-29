//! Conversion between the Python package's expression objects and [`Expr`].

use std::collections::HashMap;

use omnimatch::{Arity, Expr, ExprKind, Head, Multiset, Replacement, Substitution};
use pyo3::exceptions::{PyRecursionError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use crate::values::Values;

/// Deepest expression accepted. Conversion, comparison and dropping recurse
/// once per level.
pub const MAX_DEPTH: usize = 500;

/// The Python classes the bindings work with.
pub struct Types {
    named_atom: Py<PyType>,
    symbol_wrapper: Py<PyType>,
    wildcard: Py<PyType>,
    operation: Py<PyType>,
    operation_head: Py<PyType>,
    wildcard_head: Py<PyType>,
    arity: Py<PyType>,
    substitution: Py<PyType>,
    multiset: Py<PyType>,
    pub pattern: Py<PyType>,
    pub equal_variables: Py<PyType>,
    pub free_of: Py<PyType>,
}

impl Types {
    pub fn get(py: Python<'_>) -> PyResult<&Types> {
        static TYPES: PyOnceLock<Types> = PyOnceLock::new();
        TYPES.get_or_try_init(py, || {
            let class = |module: &str, name: &str| -> PyResult<Py<PyType>> {
                Ok(py.import(module)?.getattr(name)?.cast_into::<PyType>()?.unbind())
            };
            let expressions = "omnimatch.expressions.expressions";
            let constraints = "omnimatch.expressions.constraints";
            Ok(Types {
                named_atom: class(expressions, "NamedAtom")?,
                symbol_wrapper: class(expressions, "SymbolWrapper")?,
                wildcard: class(expressions, "Wildcard")?,
                operation: class(expressions, "Operation")?,
                operation_head: class(expressions, "OperationHead")?,
                wildcard_head: class(expressions, "WildcardOperationHead")?,
                arity: class(expressions, "Arity")?,
                substitution: class("omnimatch.expressions.substitution", "Substitution")?,
                multiset: class("multiset", "Multiset")?,
                pattern: class(expressions, "Pattern")?,
                equal_variables: class(constraints, "EqualVariablesConstraint")?,
                free_of: class(constraints, "FreeOf")?,
            })
        })
    }
}

/// True if `object` is an instance of `class` that compares like one: a
/// subclass with its own `__eq__` cannot be represented in Rust.
fn is_a(object: &Bound<'_, PyAny>, class: &Py<PyType>) -> PyResult<bool> {
    let py = object.py();
    let class = class.bind(py);
    let ty = object.get_type();
    if ty.is(class) {
        return Ok(true);
    }
    let eq = intern!(py, "__eq__");
    Ok(ty.is_subclass(class)? && ty.getattr(eq)?.is(&class.getattr(eq)?))
}

fn unsupported(object: &Bound<'_, PyAny>) -> PyErr {
    let ty = object.get_type();
    let name = ty.name().map(|n| n.to_string()).unwrap_or_default();
    PyTypeError::new_err(format!(
        "omnimatch_native does not support {name} objects (only NamedAtom, SymbolWrapper, Wildcard and Operation expressions); \
         use the matchers in omnimatch instead"
    ))
}

/// What a pattern contains that a matcher may have to reject.
#[derive(Default)]
pub struct PatternInfo {
    /// Number of nodes: bounds the recursion depth of the search.
    pub nodes: usize,
    /// Has a wildcard of fixed size other than one.
    pub long_fixed: bool,
    /// Has a named one inside a commutative operation.
    pub long_fixed_named_commutative: bool,
}

/// Python objects known for Rust values. Matching works on Rust copies; these
/// maps give back the caller's own objects in the results.
#[derive(Default)]
pub struct Objects {
    /// Converted heads by the address of the Python object, which `heads_alive` keeps valid.
    heads_by_address: HashMap<usize, Head>,
    heads_alive: Vec<Py<PyAny>>,
    heads: HashMap<Head, Py<PyAny>>,
    exprs: HashMap<Expr, Py<PyAny>>,
}

impl Objects {
    /// Convert a subject, remembering all of its subexpressions.
    pub fn subject(&mut self, object: &Bound<'_, PyAny>, values: &mut Values) -> PyResult<Expr> {
        let types = Types::get(object.py())?;
        let mut converter = Converter { objects: self, types, values, in_pattern: false };
        converter.expr(object, 0, false, &mut None)
    }

    /// Convert a pattern's expression. Only its wildcards' default values are
    /// remembered, since no other part of it can end up in a substitution.
    pub fn pattern(&mut self, object: &Bound<'_, PyAny>, values: &mut Values) -> PyResult<(Expr, PatternInfo)> {
        let types = Types::get(object.py())?;
        let mut info = Some(PatternInfo::default());
        let mut converter = Converter { objects: self, types, values, in_pattern: true };
        let expr = converter.expr(object, 0, false, &mut info)?;
        Ok((expr, info.unwrap_or_default()))
    }
}

struct Converter<'a> {
    objects: &'a mut Objects,
    types: &'a Types,
    values: &'a mut Values,
    in_pattern: bool,
}

impl Converter<'_> {
    /// `info` is `None` for subjects (and default values).
    fn expr(
        &mut self,
        object: &Bound<'_, PyAny>,
        depth: usize,
        in_commutative: bool,
        info: &mut Option<PatternInfo>,
    ) -> PyResult<Expr> {
        let py = object.py();
        let types = self.types;
        if depth > MAX_DEPTH {
            return Err(PyRecursionError::new_err(format!("expression is nested more than {MAX_DEPTH} levels deep")));
        }
        if let Some(info) = info {
            info.nodes += 1;
        }
        let variable_name = |object: &Bound<'_, PyAny>| -> PyResult<Option<String>> {
            object.getattr(intern!(py, "variable_name"))?.extract()
        };
        let expr = if is_a(object, &types.named_atom)? {
            let atom = Expr::atom(object.getattr(intern!(py, "name"))?.extract::<String>()?);
            match variable_name(object)? {
                Some(v) => atom.with_variable_name(Some(&v)),
                None => atom,
            }
        } else if is_a(object, &types.symbol_wrapper)? {
            let name = object.getattr(intern!(py, "name"))?.extract::<String>()?;
            let tag = self.values.tag(&name, &object.getattr(intern!(py, "value"))?, self.in_pattern)?;
            let atom = Expr::tagged_atom(name, tag);
            match variable_name(object)? {
                Some(v) => atom.with_variable_name(Some(&v)),
                None => atom,
            }
        } else if is_a(object, &types.operation)? {
            let head = self.head(&object.getattr(intern!(py, "head"))?)?;
            let operands = object.getattr(intern!(py, "operands"))?.cast_into::<PyList>()?;
            let operands = operands
                .iter()
                .map(|o| self.expr(&o, depth + 1, in_commutative || head.commutative, info))
                .collect::<PyResult<Vec<_>>>()?;
            Expr::try_operation(head, operands, variable_name(object)?.as_deref())
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        } else if is_a(object, &types.wildcard)? {
            let min_count = object.getattr(intern!(py, "min_count"))?.extract()?;
            let fixed_size = object.getattr(intern!(py, "fixed_size"))?.extract()?;
            let name = variable_name(object)?;
            let default = object.getattr(intern!(py, "default_value"))?;
            let default =
                if default.is_none() { None } else { Some(self.expr(&default, depth + 1, false, &mut None)?) };
            if let Some(info) = info {
                if fixed_size && min_count != 1 {
                    info.long_fixed = true;
                    info.long_fixed_named_commutative |= in_commutative && name.is_some();
                }
            }
            Expr::wildcard(min_count, fixed_size, name.as_deref(), default)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        } else {
            return Err(unsupported(object));
        };
        if info.is_none() {
            self.objects.exprs.entry(expr.clone()).or_insert_with(|| object.clone().unbind());
        }
        Ok(expr)
    }

    fn head(&mut self, object: &Bound<'_, PyAny>) -> PyResult<Head> {
        let types = self.types;
        let address = object.as_ptr() as usize;
        if let Some(head) = self.objects.heads_by_address.get(&address) {
            return Ok(head.clone());
        }
        let py = object.py();
        let wildcard = is_a(object, &types.wildcard_head)?;
        if !wildcard && !is_a(object, &types.operation_head)? {
            return Err(unsupported(object));
        }
        let arity = object.getattr(intern!(py, "arity"))?;
        let arity = match arity.getattr(intern!(py, "name"))?.extract::<String>()?.as_str() {
            "nullary" => Arity::Nullary,
            "unary" => Arity::Unary,
            "binary" => Arity::Binary,
            "ternary" => Arity::Ternary,
            "variadic" => Arity::Variadic,
            other => return Err(PyValueError::new_err(format!("unknown arity {other:?}"))),
        };
        let mut builder = Head::builder(object.getattr(intern!(py, "name"))?.extract::<String>()?)
            .arity(arity)
            .commutative(object.getattr(intern!(py, "commutative"))?.extract()?)
            .associative(object.getattr(intern!(py, "associative"))?.extract()?)
            .one_identity(object.getattr(intern!(py, "one_identity"))?.extract()?)
            .infix(object.getattr(intern!(py, "infix"))?.extract()?);
        if wildcard {
            let variable: Option<String> = object.getattr(intern!(py, "variable_name"))?.extract()?;
            builder = builder.wildcard(variable.as_deref());
        }
        let head = builder.build_unchecked();
        self.objects.heads_by_address.insert(address, head.clone());
        self.objects.heads_alive.push(object.clone().unbind());
        self.objects.heads.entry(head.clone()).or_insert_with(|| object.clone().unbind());
        Ok(head)
    }
}

/// Converts results back to Python, looking objects up in each of `sources` in turn.
pub struct ToPython<'a> {
    pub sources: [Option<&'a Objects>; 2],
}

impl ToPython<'_> {
    fn known<'py>(&self, py: Python<'py>, find: impl Fn(&Objects) -> Option<&Py<PyAny>>) -> Option<Bound<'py, PyAny>> {
        self.sources.iter().flatten().find_map(|o| find(o)).map(|o| o.bind(py).clone())
    }

    fn head<'py>(&self, py: Python<'py>, head: &Head) -> PyResult<Bound<'py, PyAny>> {
        if let Some(object) = self.known(py, |o| o.heads.get(head)) {
            return Ok(object);
        }
        let types = Types::get(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("name", &head.name)?;
        kwargs.set_item("arity", types.arity.bind(py).getattr(head.arity.name())?)?;
        kwargs.set_item("commutative", head.commutative)?;
        kwargs.set_item("associative", head.associative)?;
        kwargs.set_item("one_identity", head.one_identity)?;
        kwargs.set_item("infix", head.infix)?;
        let class = if head.wildcard {
            kwargs.set_item("variable_name", &head.head_variable)?;
            &types.wildcard_head
        } else {
            &types.operation_head
        };
        class.bind(py).call((), Some(&kwargs))
    }

    fn expr<'py>(&self, py: Python<'py>, expr: &Expr) -> PyResult<Bound<'py, PyAny>> {
        if let Some(object) = self.known(py, |o| o.exprs.get(expr)) {
            return Ok(object);
        }
        // Not part of the subject: e.g. some operands of an associative operation.
        let types = Types::get(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("variable_name", expr.variable_name())?;
        match expr.kind() {
            ExprKind::Atom { name, tag: Some(_) } => {
                // every wrapped object is part of the subject or a default value
                Err(PyRuntimeError::new_err(format!("no object is known for the atom {name:?}")))
            }
            ExprKind::Atom { name, tag: None } => types.named_atom.bind(py).call((name,), Some(&kwargs)),
            ExprKind::Wildcard(w) => {
                let default = w.default.as_ref().map(|d| self.expr(py, d)).transpose()?;
                kwargs.set_item("default_value", default)?;
                types.wildcard.bind(py).call((w.min_count, w.fixed_size), Some(&kwargs))
            }
            ExprKind::Operation { head, operands } => {
                let mut args = vec![self.head(py, head)?];
                for operand in operands {
                    args.push(self.expr(py, operand)?);
                }
                types.operation.bind(py).call(PyTuple::new(py, args)?, Some(&kwargs))
            }
        }
    }

    pub fn replacement<'py>(&self, py: Python<'py>, replacement: &Replacement) -> PyResult<Bound<'py, PyAny>> {
        match replacement {
            Replacement::Single(e) => self.expr(py, e),
            Replacement::Sequence(items) => {
                let items = items.iter().map(|e| self.expr(py, e)).collect::<PyResult<Vec<_>>>()?;
                Ok(PyTuple::new(py, items)?.into_any())
            }
            Replacement::Multiset(items) => self.multiset(py, items),
            Replacement::Head(head) => Types::get(py)?.symbol_wrapper.bind(py).call1((self.head(py, head)?,)),
        }
    }

    fn multiset<'py>(&self, py: Python<'py>, items: &Multiset<Expr>) -> PyResult<Bound<'py, PyAny>> {
        let items = items.iter().map(|e| self.expr(py, e)).collect::<PyResult<Vec<_>>>()?;
        Types::get(py)?.multiset.bind(py).call1((PyList::new(py, items)?,))
    }

    pub fn substitution<'py>(&self, py: Python<'py>, substitution: &Substitution) -> PyResult<Bound<'py, PyAny>> {
        let result = empty_substitution(py)?;
        for (name, value) in substitution.iter() {
            result.set_item(name, self.replacement(py, value)?)?;
        }
        Ok(result)
    }
}

pub fn empty_substitution(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Types::get(py)?.substitution.bind(py).call0()
}
