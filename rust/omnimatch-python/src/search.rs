//! The state of a running search, and the constraints that call back into Python.
//!
//! [`Constraint::check`] can neither fail nor be passed the Python objects of
//! the current subject, so both go through a thread-local stack of running
//! searches (a stack, because a constraint may itself start another search).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::Arc;

use omnimatch::{Constraint, EqualVariablesConstraint, FreeOf, Substitution};
use pyo3::exceptions::PyRecursionError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{empty_substitution, Objects, ToPython, Types};

/// Largest total size of the patterns being matched at once in a thread. The
/// search recurses once per pattern node and overflowing the stack would abort
/// the process. One node takes up to 3.5 kB, so this stays below 2 MB.
pub const MAX_PATTERN_NODES: usize = 500;

/// What a search costs on top of its pattern's nodes, so that constraints
/// starting searches cannot recurse without limit.
const SEARCH_COST: usize = 10;

thread_local! {
    static RUNNING: RefCell<Vec<Rc<Search>>> = const { RefCell::new(Vec::new()) };
    static USED: Cell<usize> = const { Cell::new(0) };
}

/// A running search.
pub struct Search {
    /// Objects of the matcher's patterns (many-to-one).
    shared: Option<Arc<Objects>>,
    /// Objects of the subject (and of the pattern in one-to-one matching).
    own: Objects,
    /// The first exception raised by a constraint. The search is abandoned.
    error: RefCell<Option<PyErr>>,
}

/// Unregisters the search and returns its budget, also when unwinding.
struct Running {
    cost: usize,
}

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.with(|r| r.borrow_mut().pop());
        USED.with(|u| u.set(u.get() - self.cost));
    }
}

impl Search {
    /// Run `body` with a new search registered as the thread's current one.
    /// Fails with the exception a constraint raised, if any.
    pub fn run<R>(
        shared: Option<Arc<Objects>>,
        own: Objects,
        pattern_nodes: usize,
        body: impl FnOnce(&Search) -> PyResult<R>,
    ) -> PyResult<R> {
        let cost = pattern_nodes + SEARCH_COST;
        if USED.with(Cell::get) + cost > MAX_PATTERN_NODES + SEARCH_COST {
            return Err(PyRecursionError::new_err(format!(
                "patterns being matched have more than {MAX_PATTERN_NODES} nodes in total"
            )));
        }
        let search = Rc::new(Search { shared, own, error: RefCell::new(None) });
        USED.with(|u| u.set(u.get() + cost));
        RUNNING.with(|r| r.borrow_mut().push(search.clone()));
        let running = Running { cost };
        let result = body(&search);
        drop(running);
        let error = search.error.borrow_mut().take();
        match error {
            Some(error) => Err(error),
            None => result,
        }
    }

    pub fn to_python(&self) -> ToPython<'_> {
        ToPython { sources: [Some(&self.own), self.shared.as_deref()] }
    }

    pub fn failed(&self) -> bool {
        self.error.borrow().is_some()
    }

    /// Handle a match with `f`, which returns whether to go on; stop on errors.
    pub fn on_match(&self, py: Python<'_>, f: impl FnOnce() -> PyResult<bool>) -> ControlFlow<()> {
        if self.failed() {
            return ControlFlow::Break(());
        }
        match py.check_signals().and_then(|()| f()) {
            Ok(true) => ControlFlow::Continue(()),
            Ok(false) => ControlFlow::Break(()),
            Err(error) => {
                *self.error.borrow_mut() = Some(error);
                ControlFlow::Break(())
            }
        }
    }
}

/// Gives equal Python constraints the same number, so that a matcher can share them.
#[derive(Default)]
pub struct ConstraintIds(Option<Py<PyDict>>);

impl ConstraintIds {
    fn get(&mut self, constraint: &Bound<'_, PyAny>) -> PyResult<usize> {
        let py = constraint.py();
        let ids = self.0.get_or_insert_with(|| PyDict::new(py).unbind()).bind(py);
        if let Some(id) = ids.get_item(constraint)? {
            return id.extract();
        }
        let id = ids.len();
        ids.set_item(constraint, id)?;
        Ok(id)
    }
}

/// Convert a constraint: the built-in ones that need no Python to their Rust
/// versions, all others to a [`PyConstraint`].
pub fn convert_constraint(constraint: &Bound<'_, PyAny>, ids: &mut ConstraintIds) -> PyResult<Arc<dyn Constraint>> {
    let py = constraint.py();
    let types = Types::get(py)?;
    let ty = constraint.get_type();
    if ty.is(types.equal_variables.bind(py)) {
        return Ok(Arc::new(EqualVariablesConstraint::new(variables(constraint)?)));
    }
    if ty.is(types.free_of.bind(py)) {
        let names: Vec<String> = constraint.getattr(intern!(py, "variable_names"))?.extract()?;
        let symbol: String = constraint.getattr(intern!(py, "symbol_name"))?.extract()?;
        return Ok(Arc::new(FreeOf::new(names, symbol)));
    }
    Ok(Arc::new(PyConstraint {
        id: ids.get(constraint)?,
        variables: variables(constraint)?.into_iter().map(|v| (v.clone(), v)).collect(),
        renamed: false,
        constraint: Arc::new(constraint.clone().unbind()),
    }))
}

fn variables(constraint: &Bound<'_, PyAny>) -> PyResult<BTreeSet<String>> {
    constraint.getattr(intern!(constraint.py(), "variables"))?.try_iter()?.map(|v| v?.extract()).collect()
}

/// A constraint implemented in Python.
///
/// Renaming (done by the many-to-one matcher) is handled here instead of with
/// the object's own `with_renamed_vars`: the object always sees the names it
/// was written with.
struct PyConstraint {
    constraint: Arc<Py<PyAny>>,
    id: usize,
    /// The variables it depends on: original and current names.
    variables: Vec<(String, String)>,
    renamed: bool,
}

impl std::fmt::Debug for PyConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PyConstraint({}, {:?})", self.id, self.variables)
    }
}

impl PyConstraint {
    fn call(&self, py: Python<'_>, search: &Search, substitution: &Substitution) -> PyResult<bool> {
        let to_python = search.to_python();
        let argument = if self.renamed {
            // only its own variables: the others belong to the automaton
            let argument = empty_substitution(py)?;
            for (original, current) in &self.variables {
                if let Some(value) = substitution.get(current) {
                    argument.set_item(original, to_python.replacement(py, value)?)?;
                }
            }
            argument
        } else {
            to_python.substitution(py, substitution)?
        };
        self.constraint.bind(py).call1((argument,))?.is_truthy()
    }
}

impl Constraint for PyConstraint {
    fn variables(&self) -> BTreeSet<String> {
        self.variables.iter().map(|(_, current)| current.clone()).collect()
    }

    fn check(&self, substitution: &Substitution) -> bool {
        let search = RUNNING.with(|r| r.borrow().last().cloned()).expect("constraints are checked during a search");
        if search.failed() {
            return false;
        }
        Python::attach(|py| match self.call(py, &search, substitution) {
            Ok(satisfied) => satisfied,
            Err(error) => {
                *search.error.borrow_mut() = Some(error);
                false
            }
        })
    }

    fn with_renamed_vars(&self, renaming: &HashMap<String, String>) -> Arc<dyn Constraint> {
        let rename = |name: &String| renaming.get(name).unwrap_or(name).clone();
        Arc::new(PyConstraint {
            constraint: self.constraint.clone(),
            id: self.id,
            variables: self.variables.iter().map(|(original, current)| (original.clone(), rename(current))).collect(),
            renamed: true,
        })
    }

    fn eq_key(&self) -> Option<String> {
        Some(format!("Python{}{:?}", self.id, self.variables))
    }
}
