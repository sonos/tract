use crate::dim::Assertion;
use crate::internal::*;

use super::{DimLike, sym::*};
use itertools::Itertools;
use num_integer::Integer;
use num_traits::{AsPrimitive, PrimInt, Zero};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::ops::Neg;
use std::{fmt, ops};

#[derive(Debug)]
pub enum TooEarly {
    UndeterminedSymbol(String),
    Other(String),
}

impl std::fmt::Display for TooEarly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TooEarly::UndeterminedSymbol(s) => write!(f, "Undetermined symbol in expression: {s}"),
            TooEarly::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for TooEarly {}

macro_rules! b( ($e:expr) => { Box::new($e) } );

// `Hash` stays structural while `PartialEq` accepts an algebraic second chance:
// see the `PartialEq` impl below for the rationale (the simplifier's internal
// `HashMap<TDim, _>` only ever compares within same-canonical-form buckets, so
// the standard `a == b => hash(a) == hash(b)` contract being violated outside
// that path is acceptable here).
#[allow(clippy::derived_hash_with_manual_eq)]
#[derive(Clone, Eq, Hash, Debug)]
pub enum TDim {
    Val(i64),
    Sym(Symbol),
    Add(Vec<TDim>),
    Mul(Vec<TDim>),
    MulInt(i64, Box<TDim>),
    Div(Box<TDim>, u64),
    Broadcast(Vec<TDim>),
    Min(Vec<TDim>),
    Max(Vec<TDim>),
    /// Comparison: evaluates to 1 (true) or 0 (false). lhs >= rhs
    Ge(Box<TDim>, Box<TDim>),
    /// Comparison: evaluates to 1 (true) or 0 (false). lhs == rhs
    Eq(Box<TDim>, Box<TDim>),
}

use TDim::*;

/// Structural equality on the TDim tree — what `#[derive(PartialEq)]` would
/// produce.  Used as the fast-path inside `PartialEq` (and by the simplifier's
/// internal `HashMap<TDim, _>`, which compares within same-hash buckets where
/// structural equality is the only thing that matters).
fn eq_structural(a: &TDim, b: &TDim) -> bool {
    match (a, b) {
        (Val(x), Val(y)) => x == y,
        (Sym(x), Sym(y)) => x == y,
        (Add(x), Add(y))
        | (Mul(x), Mul(y))
        | (Broadcast(x), Broadcast(y))
        | (Min(x), Min(y))
        | (Max(x), Max(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| eq_structural(a, b))
        }
        (MulInt(p, x), MulInt(q, y)) => p == q && eq_structural(x, y),
        (Div(x, p), Div(y, q)) => p == q && eq_structural(x, y),
        (Ge(a, b), Ge(c, d)) | (Eq(a, b), Eq(c, d)) => eq_structural(a, c) && eq_structural(b, d),
        _ => false,
    }
}

/// A key that only equals the same tree, where `TDim` also equals its other forms.
#[allow(clippy::derived_hash_with_manual_eq)]
#[derive(Eq, Hash)]
pub(super) struct Structural(TDim);

impl PartialEq for Structural {
    fn eq(&self, other: &Self) -> bool {
        eq_structural(&self.0, &other.0)
    }
}

// Thread-local guard: while simplifying the difference inside `eq`, fall back
// to the structural-only path for any nested `==` calls.  Without this guard
// the simplifier's internal `HashMap<TDim, i64>` would re-enter `eq` from
// inside `(self - other).simplify()`, recursing without bound on
// non-structurally-equal inputs.
std::thread_local! {
    static EQ_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl PartialEq for TDim {
    fn eq(&self, other: &Self) -> bool {
        // Fast path: structural tree equality.
        if eq_structural(self, other) {
            return true;
        }
        // Inside an enclosing simplification triggered by a previous
        // second-chance call, fall back to structural equality only.
        if EQ_GUARD.with(|g| g.get()) {
            return false;
        }
        // Skip second-chance when either side is a leaf (`Val` or `Sym`).
        // For `Val(c)` vs anything non-`Val`: if they were semantically
        // equal, the simplifier should already have folded the other side
        // to `Val(c)`; running a diff-and-simplify here just risks
        // arithmetic overflow on extreme constants (e.g. the simplifier
        // filters against `Val(i64::MAX)`/`Val(i64::MIN)` sentinels).
        // For `Sym(x)` leaves, assertion-driven equality belongs in
        // `simplify`, not in `eq`.
        if matches!(self, Val(_) | Sym(_)) || matches!(other, Val(_) | Sym(_)) {
            return false;
        }
        // Second chance: prove the difference simplifies to zero.  Two
        // algebraically equal TDims often arrive at different canonical
        // forms via different construction paths (e.g. `1 + (7S+3)/4` and
        // `((S+1)*7)/4` after blockify substitutes T → k·S in encoder
        // shapes).  Subtracting and simplifying lets the existing
        // simplifier rules cancel them out.
        EQ_GUARD.with(|g| g.set(true));
        let diff = (self.clone() - other.clone()).simplify();
        EQ_GUARD.with(|g| g.set(false));
        matches!(diff, Val(0))
    }
}

fn tdim_lexi_order(a: &TDim, b: &TDim) -> Ordering {
    match (a, b) {
        (Sym(a), Sym(b)) => a.cmp(b),
        (Val(a), Val(b)) => a.cmp(b),
        (Add(a), Add(b))
        | (Mul(a), Mul(b))
        | (Broadcast(a), Broadcast(b))
        | (Min(a), Min(b))
        | (Max(a), Max(b)) => a.len().cmp(&b.len()).then(
            a.iter()
                .zip(b.iter())
                .fold(Ordering::Equal, |acc, (a, b)| acc.then_with(|| tdim_lexi_order(a, b))),
        ),
        (MulInt(p, d), MulInt(q, e)) => p.cmp(q).then_with(|| tdim_lexi_order(d, e)),
        (Div(d, p), Div(e, q)) => p.cmp(q).then_with(|| tdim_lexi_order(d, e)),
        (Sym(_), _) => Ordering::Less,
        (_, Sym(_)) => Ordering::Greater,
        (Val(_), _) => Ordering::Less,
        (_, Val(_)) => Ordering::Greater,
        (Add(_), _) => Ordering::Less,
        (_, Add(_)) => Ordering::Greater,
        (Mul(_), _) => Ordering::Less,
        (_, Mul(_)) => Ordering::Greater,
        (MulInt(_, _), _) => Ordering::Less,
        (_, MulInt(_, _)) => Ordering::Greater,
        (Broadcast(_), _) => Ordering::Less,
        (_, Broadcast(_)) => Ordering::Greater,
        (Min(_), _) => Ordering::Less,
        (_, Min(_)) => Ordering::Greater,
        (Max(_), _) => Ordering::Less,
        (_, Max(_)) => Ordering::Greater,
        (Ge(a1, b1), Ge(a2, b2)) | (Eq(a1, b1), Eq(a2, b2)) => {
            tdim_lexi_order(a1, a2).then_with(|| tdim_lexi_order(b1, b2))
        }
        (Ge(_, _) | Eq(_, _), _) => Ordering::Less,
        (_, Ge(_, _) | Eq(_, _)) => Ordering::Greater,
    }
}

/// `Div(Add(terms), q)` — try to extract every `MulInt(c, X)` where `c % q == 0`
/// out of the Div, leaving only a constant remainder in `[0, q)`.
///
/// Returns `Some(simplified)` when the residual constant is in `[0, q)` and
/// every extracted symbolic factor `X` is provably non-negative — both
/// conditions are required for soundness under tract's truncating
/// division (`Rust i64 /`):
///
/// * the constant being in `[0, q)` makes `c/q_trunc = 0`;
/// * `X ≥ 0` makes the identity `(k·X + c)/k_trunc = X` hold (it fails
///   at e.g. `X = -1, k = 2, c = 0` because truncation rounds toward zero).
///
/// The `Val` arm above already handles constants outside `[0, q)`, so by
/// the time we get here `terms` contains at most one `Val` and any number
/// of `MulInt(c, X)` / other shapes.
fn try_divide_multiple_plus_remainder(
    terms: &[TDim],
    q: u64,
    scope: &SymbolScopeData,
    extra: &[Assertion],
) -> Option<TDim> {
    let mut quotients: Vec<TDim> = vec![];
    let mut const_rem: i64 = 0;
    let mut any_extracted = false;
    for term in terms {
        match term {
            MulInt(c, x) if *c != 0 && c.rem_euclid(q as i64) == 0 => {
                if !scope.prove_positive_or_zero_with_extra(x, extra) {
                    return None;
                }
                let new_coeff = c / (q as i64);
                quotients.push(if new_coeff == 1 {
                    (**x).clone()
                } else if new_coeff == -1 {
                    MulInt(-1, x.clone())
                } else {
                    MulInt(new_coeff, x.clone())
                });
                any_extracted = true;
            }
            Val(v) => const_rem += v,
            _ => return None,
        }
    }
    if !any_extracted {
        return None;
    }
    if !(0..q as i64).contains(&const_rem) {
        return None;
    }
    Some(if quotients.len() == 1 { quotients.remove(0) } else { Add(quotients) })
}

impl fmt::Display for TDim {
    fn fmt(&self, fmt: &mut fmt::Formatter) -> fmt::Result {
        match &self {
            Sym(sym) => write!(fmt, "{sym}"),
            Val(it) => write!(fmt, "{it}"),
            Add(it) => write!(fmt, "{}", it.iter().map(|x| format!("{x}")).join("+")),
            Mul(it) => write!(fmt, "{}", it.iter().map(|x| format!("({x})")).join("*")),
            Broadcast(it) => {
                write!(fmt, "broadcast({})", it.iter().map(|x| format!("({x})")).join(", "))
            }
            Min(it) => write!(fmt, "min({})", it.iter().map(|x| format!("{x}")).join(",")),
            Max(it) => write!(fmt, "max({})", it.iter().map(|x| format!("{x}")).join(",")),
            MulInt(a, b) => write!(fmt, "{a}*{b}"),
            Div(a, b) => write!(fmt, "({a})/{b}"),
            Ge(a, b) => write!(fmt, "({a}>={b})"),
            Eq(a, b) => write!(fmt, "({a}=={b})"),
        }
    }
}

impl TDim {
    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self, Val(1))
    }

    #[inline]
    /// Concrete value of the dim, or a lightweight `TooEarly` for a symbolic
    /// one. The error is a plain enum — no anyhow conversion, no message
    /// formatting, and (crucially) no backtrace — so probing concreteness by
    /// discarding the error (`.ok()`, `if let Ok`) is cheap. Use `?` in a
    /// `TractResult` context to promote a genuine failure to a full error.
    pub fn to_i64(&self) -> Result<i64, TooEarly> {
        if let Val(v) = self { Ok(*v) } else { Err(TooEarly::UndeterminedSymbol(self.to_string())) }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        if let Val(v) = self { Some(*v) } else { None }
    }

    /// Non-erroring counterpart of `eval_to_i64`: returns `None` instead of
    /// building an error when a symbol is undetermined or arithmetic overflows.
    /// Use this on hot paths that only want the constant value and discard the
    /// reason for failure, so no message string is formatted and (crucially,
    /// when `RUST_BACKTRACE` is set) no backtrace is captured.
    pub fn maybe_eval_to_i64(&self, values: &SymbolValues) -> Option<i64> {
        match self {
            Sym(sym) => values.get(sym),
            Val(v) => Some(*v),
            Add(terms) => terms
                .iter()
                .try_fold(0i64, |acc, it| acc.checked_add(it.maybe_eval_to_i64(values)?)),
            Mul(terms) => terms
                .iter()
                .try_fold(1i64, |acc, it| acc.checked_mul(it.maybe_eval_to_i64(values)?)),
            Min(terms) => terms
                .iter()
                .try_fold(i64::MAX, |acc, it| Some(acc.min(it.maybe_eval_to_i64(values)?))),
            Max(terms) => terms
                .iter()
                .try_fold(i64::MIN, |acc, it| Some(acc.max(it.maybe_eval_to_i64(values)?))),
            Broadcast(terms) => terms.iter().try_fold(1i64, |acc, it| {
                (acc as usize)
                    .broadcast(it.maybe_eval_to_i64(values)? as usize)
                    .ok()
                    .map(|x| x as i64)
            }),
            Div(a, q) => a.maybe_eval_to_i64(values)?.checked_div(*q as i64),
            MulInt(p, a) => a.maybe_eval_to_i64(values)?.checked_mul(*p),
            Ge(a, b) => Some((a.maybe_eval_to_i64(values)? >= b.maybe_eval_to_i64(values)?) as i64),
            Eq(a, b) => Some((a.maybe_eval_to_i64(values)? == b.maybe_eval_to_i64(values)?) as i64),
        }
    }

    pub fn eval_to_i64(&self, values: &SymbolValues) -> TractResult<i64> {
        match self {
            Sym(sym) => {
                let Some(v) = values.get(sym) else {
                    Err(TooEarly::UndeterminedSymbol(self.to_string()))?
                };
                Ok(v)
            }
            Val(v) => Ok(*v),
            Add(terms) => terms.iter().try_fold(0i64, |acc, it| {
                let x = it.eval_to_i64(values)?;
                acc.checked_add(x)
                    .with_context(|| format!("Overflow in TDim addition ({acc} + {x})"))
            }),
            Mul(terms) => terms.iter().try_fold(1i64, |acc, it| {
                let x = it.eval_to_i64(values)?;
                acc.checked_mul(x)
                    .with_context(|| format!("Overflow in TDim multiplication ({acc} * {x})"))
            }),
            Min(terms) => terms
                .iter()
                .try_fold(i64::MAX, |acc, it| it.eval_to_i64(values).map(|x| acc.min(x))),
            Max(terms) => terms
                .iter()
                .try_fold(i64::MIN, |acc, it| it.eval_to_i64(values).map(|x| acc.max(x))),
            Broadcast(terms) => terms.iter().try_fold(1i64, |acc, it| {
                it.eval_to_i64(values)
                    .and_then(|x| ((acc as usize).broadcast(x as usize)).map(|x| x as i64))
            }),
            Div(a, q) => {
                let a = a.eval_to_i64(values)?;
                a.checked_div(*q as i64).with_context(|| format!("Division by zero ({a} / {q})"))
            }
            MulInt(p, a) => {
                let x = a.eval_to_i64(values)?;
                x.checked_mul(*p)
                    .with_context(|| format!("Overflow in TDim multiplication ({x} * {p})"))
            }
            Ge(a, b) => Ok(if a.eval_to_i64(values)? >= b.eval_to_i64(values)? { 1 } else { 0 }),
            Eq(a, b) => Ok(if a.eval_to_i64(values)? == b.eval_to_i64(values)? { 1 } else { 0 }),
        }
    }

    pub fn eval(&self, values: &SymbolValues) -> TDim {
        match self {
            Sym(sym) => values.get(sym).map(Val).unwrap_or_else(|| Sym(sym.clone())),
            Val(v) => Val(*v),
            Add(terms) => terms.iter().fold(Val(0), |acc, it| -> TDim { acc + it.eval(values) }),
            Mul(terms) => terms.iter().fold(Val(1), |acc, it| -> TDim { acc * it.eval(values) }),
            Min(terms) => {
                terms.iter().fold(Val(i64::MAX), |acc, it| -> TDim { acc.mini(it.eval(values)) })
            }
            Max(terms) => {
                terms.iter().fold(Val(i64::MIN), |acc, it| -> TDim { acc.maxi(it.eval(values)) })
            }
            Broadcast(terms) => terms.iter().fold(Val(1), |acc, it| -> TDim {
                acc.broadcast(it.eval(values)).unwrap_or_else(|_| self.clone())
            }),
            Div(a, q) => a.eval(values) / *q as i64,
            MulInt(p, a) => a.eval(values) * *p,
            Ge(a, b) => {
                let a2 = a.eval(values);
                let b2 = b.eval(values);
                if let (Val(av), Val(bv)) = (&a2, &b2) {
                    Val(if av >= bv { 1 } else { 0 })
                } else {
                    Ge(b!(a2), b!(b2))
                }
            }
            Eq(a, b) => {
                let a2 = a.eval(values);
                let b2 = b.eval(values);
                if let (Val(av), Val(bv)) = (&a2, &b2) {
                    Val(if av == bv { 1 } else { 0 })
                } else {
                    Eq(b!(a2), b!(b2))
                }
            }
        }
    }

    pub fn eval_with_scenario(&self, scenario: &str) -> TDim {
        if let Val(v) = self {
            return Val(*v);
        }
        let scope = self.find_scope().unwrap();
        let scope = scope.0;
        let locked = scope.lock();
        let scope = locked.borrow();
        self.clone().simplify_rec(&scope, Some(scenario), &[])
    }

    pub fn substitute(&self, from: &Symbol, to: &Self) -> TractResult<Self> {
        self.substitute_all(&std::collections::HashMap::from([(from.clone(), to.clone())]))
    }

    pub fn substitute_all(
        &self,
        map: &std::collections::HashMap<Symbol, Self>,
    ) -> TractResult<Self> {
        match self {
            Sym(sym) => Ok(map.get(sym).cloned().unwrap_or_else(|| self.clone())),
            Val(v) => Ok(Val(*v)),
            Add(terms) => terms.iter().try_fold(Val(0), |acc, it| -> TractResult<TDim> {
                Ok(acc + it.substitute_all(map)?)
            }),
            Mul(terms) => terms.iter().try_fold(Val(1), |acc, it| -> TractResult<TDim> {
                Ok(acc * it.substitute_all(map)?)
            }),
            Broadcast(terms) => terms.iter().try_fold(Val(1), |acc, it| -> TractResult<TDim> {
                acc.broadcast(it.substitute_all(map)?)
            }),
            Min(terms) => terms.iter().try_fold(Val(i64::MAX), |acc, it| -> TractResult<TDim> {
                Ok(acc.mini(it.substitute_all(map)?))
            }),
            Max(terms) => terms.iter().try_fold(Val(i64::MIN), |acc, it| -> TractResult<TDim> {
                Ok(acc.maxi(it.substitute_all(map)?))
            }),
            Div(a, q) => Ok(a.substitute_all(map)? / *q as i64),
            MulInt(p, a) => Ok(a.substitute_all(map)? * *p),
            Ge(a, b) => Ok(Ge(b!(a.substitute_all(map)?), b!(b.substitute_all(map)?))),
            Eq(a, b) => Ok(Eq(b!(a.substitute_all(map)?), b!(b.substitute_all(map)?))),
        }
    }

    /// The cheapest form of `self`, kept in its scope until the assertions change.
    pub fn reduce(self) -> TDim {
        if matches!(self, Val(_)) {
            return self;
        }
        // Under `EQ_GUARD` nested comparisons are structural only: such a form is not kept.
        let scope = if EQ_GUARD.with(|g| g.get()) { None } else { self.single_scope() };
        let Some(scope) = scope else {
            return self.search_reduction();
        };
        let locked = scope.0.lock();
        let key = Structural(self);
        if let Some(reduced) = locked.borrow().reduction(&key) {
            return reduced;
        }
        let reduced = key.0.clone().search_reduction();
        locked.borrow().keep_reduction(key, &reduced);
        reduced
    }

    fn search_reduction(self) -> TDim {
        self.simplify()
            .wiggle()
            .into_iter()
            .sorted_by(tdim_lexi_order)
            .unique()
            .map(|e| e.simplify())
            .min_by_key(|e| e.cost())
            .unwrap()
    }

    fn cost(&self) -> usize {
        use self::TDim::*;
        match self {
            Sym(_) | Val(_) => 1,
            Add(terms) => 2 * terms.iter().map(TDim::cost).sum::<usize>(),
            Mul(terms) => 3 * terms.iter().map(TDim::cost).sum::<usize>(),
            Broadcast(terms) => 4 * terms.iter().map(TDim::cost).sum::<usize>(),
            Min(terms) | Max(terms) => 5 * terms.iter().map(TDim::cost).sum::<usize>(),
            Div(a, _) => 3 * a.cost(),
            MulInt(_, a) => 2 * a.cost(),
            Ge(a, b) | Eq(a, b) => 5 * (a.cost() + b.cost()),
        }
    }

    fn wiggle(&self) -> Vec<TDim> {
        use self::TDim::*;
        match self {
            Sym(_) | Val(_) | Mul(_) | Broadcast(_) | Min(_) | Max(_) | Ge(_, _) | Eq(_, _) => {
                vec![self.clone()]
            }
            Add(terms) => {
                let mut forms = vec![];
                let sub_exprs = terms.iter().map(|e| e.wiggle()).multi_cartesian_product();

                fn first_div_term(terms: &[TDim]) -> Option<(usize, &TDim, u64)> {
                    terms.iter().enumerate().find_map(|(index, t)| match t {
                        Div(numerator, quotient) => Some((index, &**numerator, *quotient)),
                        _ => None,
                    })
                }

                fn generate_new_numerator(
                    div_index: usize,
                    numerator: &TDim,
                    quotient: u64,
                    expr: &[TDim],
                ) -> Vec<TDim> {
                    expr.iter()
                        .enumerate()
                        .map(|(index, term)| {
                            if index == div_index {
                                numerator.clone()
                            } else {
                                MulInt(quotient as i64, Box::new(term.clone()))
                            }
                        })
                        .collect()
                }

                for expr in sub_exprs {
                    if let Some((div_index, numerator, quotient)) = first_div_term(&expr) {
                        let new_numerator =
                            generate_new_numerator(div_index, numerator, quotient, &expr);
                        forms.push(Div(Box::new(Add(new_numerator)), quotient))
                    }

                    forms.push(Add(expr));
                }
                forms
            }
            MulInt(p, a) => a.wiggle().into_iter().map(|a| MulInt(*p, b!(a))).collect(),
            Div(_, 0) => vec![self.clone()],
            Div(a, q) => {
                let mut forms = vec![];
                for num in a.wiggle() {
                    if let Add(terms) = &num {
                        let (integer, non_integer): (Vec<_>, Vec<_>) =
                            terms.iter().cloned().partition(|a| a.gcd() % q == 0);
                        // Skip when the non-integer bucket holds a constant:
                        // under tract's truncating `/`, splitting (k·X+c)/k →
                        // X + c/k is unsound for negative X (X=-1, k=2, c=1:
                        // (-1)/2 = 0 ≠ X). The sound version, gated on
                        // prove_positive_or_zero, lives in simplify_rec::Div
                        // via try_divide_multiple_plus_remainder. Cases where
                        // the remainder is purely symbolic (e.g. A%2 → /2
                        // lowers to (A − 2·(A/2))/2, non_integer=[A]) stay
                        // here: the emitted Div(non_integer, q) cancels with
                        // the extracted quotient and reduces to zero.
                        if !non_integer.iter().any(|t| matches!(t, Val(_))) {
                            let mut new_terms =
                                integer.iter().map(|i| i.div(*q)).collect::<Vec<_>>();
                            if non_integer.len() > 0 {
                                new_terms.push(Div(b!(Add(non_integer)), *q));
                            }
                            forms.push(Add(new_terms))
                        }
                    }
                    forms.push(Div(b!(num), *q))
                }
                forms
            }
        }
    }

    fn find_any_sym(tdim: &TDim) -> Option<&Symbol> {
        match tdim {
            Val(_) => None,
            Sym(s) => Some(s),
            Add(terms) | Mul(terms) | Min(terms) | Max(terms) | Broadcast(terms) => {
                terms.iter().find_map(Self::find_any_sym)
            }
            MulInt(_, t) | Div(t, _) => Self::find_any_sym(t),
            Ge(a, b) | Eq(a, b) => Self::find_any_sym(a).or_else(|| Self::find_any_sym(b)),
        }
    }

    pub fn find_scope(&self) -> Option<SymbolScope> {
        Self::find_any_sym(self).and_then(|s| s.scope().clone())
    }

    /// The scope of the symbols of `self` when they all share it.
    fn single_scope(&self) -> Option<SymbolScope> {
        fn within(tdim: &TDim, scope: &SymbolScope) -> bool {
            match tdim {
                Val(_) => true,
                Sym(s) => s.belongs_to(scope),
                Add(terms) | Mul(terms) | Min(terms) | Max(terms) | Broadcast(terms) => {
                    terms.iter().all(|t| within(t, scope))
                }
                MulInt(_, t) | Div(t, _) => within(t, scope),
                Ge(a, b) | Eq(a, b) => within(a, scope) && within(b, scope),
            }
        }
        self.find_scope().filter(|scope| within(self, scope))
    }

    /// Fully distribute every `Mul` of `Add`s in `self` into a flat sum of
    /// products, then `simplify`.  Used to compare two algebraically equal
    /// but differently-factored TDims for equality (e.g. Reshape volume
    /// checks on graphs where the same dimension is built two ways).
    ///
    /// Cost can blow up combinatorially on very deeply factored expressions
    /// — call this only at boundaries where structural equality is needed,
    /// not as a general-purpose simplifier.
    pub fn expand_polynomial(self) -> TDim {
        use self::TDim::*;
        match self {
            Mul(terms) => {
                let terms: Vec<TDim> = terms.into_iter().map(Self::expand_polynomial).collect();
                if let Some(add_idx) = terms.iter().position(|t| matches!(t, Add(_))) {
                    let Add(add_terms) = terms[add_idx].clone() else { unreachable!() };
                    let others: Vec<TDim> = terms
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != add_idx)
                        .map(|(_, t)| t.clone())
                        .collect();
                    Add(add_terms
                        .into_iter()
                        .map(|t| {
                            let mut product = others.clone();
                            product.push(t);
                            Mul(product).expand_polynomial()
                        })
                        .collect())
                    .simplify()
                } else {
                    Mul(terms).simplify()
                }
            }
            MulInt(c, inner) => MulInt(c, Box::new(inner.expand_polynomial())).simplify(),
            Add(terms) => Add(terms.into_iter().map(Self::expand_polynomial).collect()).simplify(),
            Div(a, q) => Div(Box::new(a.expand_polynomial()), q).simplify(),
            Min(terms) => Min(terms.into_iter().map(Self::expand_polynomial).collect()).simplify(),
            Max(terms) => Max(terms.into_iter().map(Self::expand_polynomial).collect()).simplify(),
            Broadcast(terms) => {
                Broadcast(terms.into_iter().map(Self::expand_polynomial).collect()).simplify()
            }
            Ge(a, b) => {
                Ge(Box::new(a.expand_polynomial()), Box::new(b.expand_polynomial())).simplify()
            }
            Eq(a, b) => {
                Eq(Box::new(a.expand_polynomial()), Box::new(b.expand_polynomial())).simplify()
            }
            it @ (Sym(_) | Val(_)) => it,
        }
    }

    pub fn simplify(self) -> TDim {
        use self::TDim::*;
        if let Some(v) = self.maybe_eval_to_i64(&SymbolValues::default()) {
            return Val(v);
        }
        let Some(scope) = self.find_scope() else {
            return self;
        };
        let scope = scope.0;
        let locked = scope.lock();
        let scope = locked.borrow();
        let it = self.simplify_rec(&scope, None, &[]);
        let mut current: Option<TDim> = None;
        for scenario in scope.scenarios() {
            let v = it.clone().simplify_rec(&scope, Some(scenario), &[]);
            if current.is_some_and(|c| c != v) {
                return it;
            } else {
                current = Some(v);
            }
        }
        current.unwrap_or(it)
    }

    pub fn simplify_with_extra_assertions(self, extra: &[Assertion]) -> TDim {
        use self::TDim::*;
        if extra.is_empty() {
            return self.simplify();
        }
        if let Some(v) = self.maybe_eval_to_i64(&SymbolValues::default()) {
            return Val(v);
        }
        let Some(scope) = self.find_scope() else {
            return self;
        };
        let scope = scope.0;
        let locked = scope.lock();
        let scope = locked.borrow();
        let it = self.simplify_rec(&scope, None, extra);
        let mut current: Option<TDim> = None;
        for scenario in scope.scenarios() {
            let v = it.clone().simplify_rec(&scope, Some(scenario), extra);
            if current.is_some_and(|c| c != v) {
                return it;
            } else {
                current = Some(v);
            }
        }
        current.unwrap_or(it)
    }

    fn simplify_rec(
        self,
        scope: &SymbolScopeData,
        scenario: Option<&str>,
        extra: &[Assertion],
    ) -> TDim {
        match self {
            Add(mut terms) => {
                #[allow(clippy::mutable_key_type)]
                let mut simplified_terms: HashMap<TDim, i64> = HashMap::new();
                // Terms whose coefficient would overflow the one already collected stay unmerged.
                let mut unmerged: Vec<TDim> = vec![];
                // factorize common sub-expr
                while let Some(term) = terms.pop() {
                    let simplified = term.simplify_rec(scope, scenario, extra);
                    let (key, coef) = match simplified {
                        Val(0) => continue,
                        Add(members) => {
                            terms.extend(members);
                            continue;
                        }
                        Val(value) => (Val(1), value),
                        MulInt(value, factor) => (*factor, value),
                        n => (n, 1),
                    };
                    let collected = simplified_terms.entry(key.clone()).or_insert(0);
                    if let Some(sum) = collected.checked_add(coef) {
                        *collected = sum;
                    } else if key == Val(1) {
                        unmerged.push(Val(coef));
                    } else {
                        unmerged.push(MulInt(coef, Box::new(key)));
                    }
                }

                pub fn evaluate_count(term: TDim, count: i64) -> Option<TDim> {
                    match count {
                        0 => None,
                        _ if term == TDim::Val(1) => Some(TDim::Val(count)),
                        1 => Some(term),
                        _ => Some(TDim::MulInt(count, Box::new(term))),
                    }
                }

                // Pull the integer GCD of all term coefficients out as a
                // common factor: e.g. Add([Val(6), MulInt(14, S)]) becomes
                // MulInt(2, Add([Val(3), MulInt(7, S)])).  The downstream
                // Div(MulInt(p, a), q) arm then cancels (p, q) gcd, so
                // (6 + 14·S) / 8 reduces to (3 + 7·S) / 4 with no special
                // Div-over-Add rule needed.
                //
                // Only consider entries with non-zero counts — zero-count
                // entries (canceled-out factors) get filtered later, but
                // would otherwise drag the gcd to spurious values.  Only
                // factor when at least one surviving entry has a
                // non-constant key, otherwise the Add reduces to a single
                // `Val` and wrapping it in `MulInt(g, Val(c/g))` is a
                // strict regression in canonical form.
                let has_non_const = unmerged.is_empty()
                    && simplified_terms.iter().any(|(k, &c)| c != 0 && !matches!(k, Val(_)));
                let coef_gcd = if has_non_const {
                    simplified_terms
                        .values()
                        .filter(|&&c| c != 0)
                        .map(|c| c.unsigned_abs() as i64)
                        .reduce(|a, b| a.gcd(&b))
                        .unwrap_or(0)
                } else {
                    0
                };
                let outer_factor = if coef_gcd > 1 {
                    for v in simplified_terms.values_mut() {
                        *v /= coef_gcd;
                    }
                    Some(coef_gcd)
                } else {
                    None
                };

                let mut members: Vec<TDim> = simplified_terms
                    .into_iter()
                    .filter_map(|(term, count)| evaluate_count(term, count))
                    .collect();
                members.sort_by(tdim_lexi_order);
                members.extend(unmerged);

                let inner = match members.len() {
                    0 => TDim::Val(0),
                    1 => members.into_iter().next().unwrap(),
                    _ => TDim::Add(members),
                };
                match outer_factor {
                    None => inner,
                    Some(_) if matches!(inner, TDim::Val(0)) => TDim::Val(0),
                    Some(g) => TDim::MulInt(g, Box::new(inner)),
                }
            }
            Mul(terms) => {
                // Distribute over Add: if exactly one factor is an Add,
                // expand Mul([a, Add([b, c])]) => Add([Mul([a, b]), Mul([a, c])]).
                // This lets (T+1)*P simplify to T*P + P, which is needed for
                // cancellation in expressions like (T+1)*P - T*P.
                //
                // Multi-Add Muls are *not* eagerly expanded here — keeping them
                // factored matters for `maybe_div`'s bag-of-factors path, which
                // cancels common Add factors symbolically (e.g. dividing
                // 16B·(1+Y)² by 8B·(1+Y) needs the (1+Y)s to be visible as
                // factors, not melted into a polynomial sum).  Use
                // `expand_polynomial` if you need a fully distributed canonical
                // form for equality comparisons (see Reshape volume check).
                {
                    let add_indices: Vec<usize> = terms
                        .iter()
                        .enumerate()
                        .filter(|(_, t)| matches!(t, Add(_)))
                        .map(|(i, _)| i)
                        .collect();
                    if add_indices.len() == 1 {
                        let add_idx = add_indices[0];
                        let Add(add_terms) = &terms[add_idx] else { unreachable!() };
                        let other_factors: Vec<TDim> = terms
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != add_idx)
                            .map(|(_, t)| t.clone())
                            .collect();
                        let distributed: Vec<TDim> = add_terms
                            .iter()
                            .map(|at| {
                                let mut product = other_factors.clone();
                                product.push(at.clone());
                                Mul(product)
                            })
                            .collect();
                        return Add(distributed).simplify_rec(scope, scenario, extra);
                    }
                }

                // in case a term is a multiplication itself, flatten it
                // e.g., (a*b)*c => a*b*c, and MulInt(k, x) => Val(k)*x
                let mut flattened_terms = vec![];
                for t in terms {
                    match t.clone().reduce() {
                        Mul(inner_terms) => flattened_terms.extend(inner_terms),
                        MulInt(k, inner) => {
                            flattened_terms.push(Val(k));
                            flattened_terms.push(*inner);
                        }
                        other => flattened_terms.push(other),
                    }
                }
                let mut terms = flattened_terms;

                let mut gcd = Mul(terms.clone()).gcd() as i64;
                if gcd == 0 {
                    return Val(0);
                }
                terms = if gcd != 1 {
                    terms
                        .into_iter()
                        .map(|t| {
                            let gcd = t.gcd();
                            (t / gcd).simplify_rec(scope, scenario, extra)
                        })
                        .collect()
                } else {
                    terms
                };
                if terms.iter().filter(|t| t == &&Val(-1)).count() % 2 == 1 {
                    gcd = -gcd;
                }
                terms.retain(|t| !t.is_one() && t != &Val(-1));
                terms.sort_by(tdim_lexi_order);

                match (gcd, terms.len()) {
                    (_, 0) => Val(gcd), // Case #1: If 0 variables, return product
                    (0, _) => Val(0),   // Case #2: Result is 0 if coef is 0 (actually
                    // unreachable as we check at the beginning)
                    (1, 1) => terms.remove(0), // Case #3: Product is 1, so return the only term
                    (1, _) => Mul(terms), // Case #4: Product is 1, so return the non-integer terms
                    (_, 1) => MulInt(gcd, Box::new(terms.remove(0))), // Case #5: Single variable, convert to 1 MulInt
                    _ => MulInt(gcd, Box::new(Mul(terms))), // Case #6: Multiple variables, convert to MulInt
                }
            }
            MulInt(coef, expr) => {
                match *expr {
                    MulInt(c2, inner) => {
                        if let Some(c) = coef.checked_mul(c2) {
                            return MulInt(c, inner).simplify_rec(scope, scenario, extra);
                        } else {
                            return MulInt(coef, Box::new(MulInt(c2, inner)));
                        }
                    }
                    Val(v) => {
                        return coef
                            .checked_mul(v)
                            .map(Val)
                            .unwrap_or_else(|| MulInt(coef, Box::new(Val(v))));
                    }
                    _ => {}
                }

                let simplified = expr.simplify_rec(scope, scenario, extra);
                match (coef, simplified) {
                    (0, _) => Val(0), // Case #1: If coef is 0, return 0
                    (1, s) => s,      // Case #2: If coef is 1, return the simplified expression
                    (_, Add(terms)) => Add(terms
                        .into_iter()
                        .map(|term| {
                            MulInt(coef, Box::new(term)).simplify_rec(scope, scenario, extra)
                        })
                        .collect()), // Case #3: If expression is an addition, distribute the coef
                    (c, Val(v)) => {
                        c.checked_mul(v).map(Val).unwrap_or_else(|| MulInt(c, Box::new(Val(v))))
                    } // Case #4: If expression is a value, combine coefs
                    (c, MulInt(v, inner)) => {
                        if let Some(cv) = c.checked_mul(v) {
                            MulInt(cv, inner) // Case #5: If expression is a MulInt, combine coefs
                        } else {
                            MulInt(c, Box::new(MulInt(v, inner)))
                        }
                    }
                    (_, s) => MulInt(coef, Box::new(s)), // Case #6: Otherwise, return the original
                }
            }
            Div(a, 0) => Div(b!(a.simplify_rec(scope, scenario, extra)), 0),
            Div(a, q) => {
                if q == 1 {
                    return a.simplify_rec(scope, scenario, extra);
                } else if let Div(a, q2) = *a {
                    return Div(a, q * q2).simplify_rec(scope, scenario, extra);
                }
                let a = a.simplify_rec(scope, scenario, extra);
                if let Val(a) = a {
                    Val(a / q as i64)
                } else if let MulInt(-1, a) = a {
                    MulInt(-1, b!(Div(a, q)))
                } else if let Add(mut terms) = a {
                    if terms
                        .iter()
                        .any(|t| if let MulInt(-1, s) = t { matches!(&**s, Sym(_)) } else { false })
                    {
                        MulInt(
                            -1,
                            b!(Div(
                                b!(Add(terms.into_iter().map(|t| MulInt(-1, b!(t))).collect())
                                    .simplify_rec(scope, scenario, extra)),
                                q
                            )),
                        )
                    } else if let Some(val) = terms
                        .iter()
                        .find_map(|t| if let Val(v) = t { Some(*v) } else { None })
                        .and_then(|v| {
                            if v >= q as i64 {
                                Some(v / q as i64)
                            } else if v < 0 {
                                Some(-Integer::div_ceil(&-v, &(q as i64)))
                            } else {
                                None
                            }
                        })
                    {
                        terms.push(Val(-val * q as i64));
                        // simplify_rec the inner Div too so that follow-up rules
                        // (e.g. divide-multiple-plus-remainder below) can collapse
                        // it once the Val extraction has tidied up the residual.
                        let inner = Div(b!(Add(terms).simplify_rec(scope, scenario, extra)), q)
                            .simplify_rec(scope, scenario, extra);
                        Add(vec![Val(val), inner])
                    } else if let Some(simplified) =
                        try_divide_multiple_plus_remainder(&terms, q, scope, extra)
                    {
                        // Match `Div(Add([k·X, …, c]), k)` where:
                        //   - one or more terms have a coefficient that is a multiple of q,
                        //   - the rest sum to a constant in [0, q),
                        //   - every extracted X is provably non-negative.
                        // Then `(k·X + c)/k = X + 0 = X` under tract's truncating
                        // division.  This is sound for X ≥ 0 only — at X = -1
                        // the truncation rounds toward zero, not floor, breaking
                        // the identity.  We use prove_positive_or_zero to gate.
                        simplified.simplify_rec(scope, scenario, extra)
                    } else if let Some(found_idx) = terms.iter().position(|term| {
                        // Rule: (Y − q·(Y/q)) / q = 0  [i.e. (Y mod q) / q = 0]
                        // Always sound: |Y mod q| < q so (Y mod q)/q = 0 under
                        // truncating division regardless of sign of Y.
                        matches!(term, MulInt(p, inner)
                            if *p == -(q as i64)
                            && matches!(inner.as_ref(), Div(_, q2) if *q2 == q))
                    }) {
                        let MulInt(_, inner) = &terms[found_idx] else { unreachable!() };
                        let Div(y, _) = inner.as_ref() else { unreachable!() };
                        let remaining: Vec<TDim> = terms
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != found_idx)
                            .map(|(_, t)| t.clone())
                            .collect();
                        let remaining_sum = match remaining.len() {
                            0 => Val(0),
                            1 => remaining.into_iter().next().unwrap(),
                            _ => Add(remaining),
                        };
                        if eq_structural(&remaining_sum, y) {
                            Val(0)
                        } else {
                            Div(b!(Add(terms)), q)
                        }
                    } else {
                        Div(b!(Add(terms)), q)
                    }
                } else if let MulInt(p, a) = a {
                    if p == q as i64 {
                        a.simplify()
                    } else {
                        let gcd = p.abs().gcd(&(q as i64));
                        if gcd == p {
                            Div(a, q / gcd as u64)
                        } else if gcd == q as i64 {
                            MulInt(p / gcd, a)
                        } else if gcd > 1 {
                            Div(b!(MulInt(p / gcd, a)), q / gcd as u64)
                                .simplify_rec(scope, scenario, extra)
                        } else {
                            Div(b!(MulInt(p, a)), q)
                        }
                    }
                } else {
                    Div(b!(a), q)
                }
            }
            Broadcast(terms) => {
                let mut terms: Vec<TDim> = terms
                    .iter()
                    .map(|s| s.clone().simplify_rec(scope, scenario, extra))
                    .flat_map(|t| if let Broadcast(t) = t { t } else { vec![t] })
                    .filter(|t| !t.is_one())
                    .sorted_by(tdim_lexi_order)
                    .dedup()
                    .collect_vec();
                // a#min(a,b) if a>0 && b>0 => a
                match &*terms {
                    [] => Val(1),
                    [_] => terms.remove(0),
                    [a, Min(m)] | [Min(m), a]
                        if m.contains(a)
                            && m.iter()
                                .all(|t| scope.prove_strict_positive_with_extra(t, extra)) =>
                    {
                        a.clone()
                    }
                    _ => Broadcast(terms),
                }
            }

            Min(terms) => {
                let mut flatten: Vec<TDim> = terms
                    .into_iter()
                    .map(|t| t.simplify_rec(scope, scenario, extra))
                    .flat_map(|t| if let Min(t) = t { t } else { vec![t] })
                    .filter(|t| t != &Val(i64::MAX))
                    .sorted_by(tdim_lexi_order)
                    .dedup()
                    .collect();
                #[allow(clippy::mutable_key_type)]
                let mut redundant = HashSet::<TDim>::default();
                for pair in flatten.iter().permutations(2) {
                    let (a, b) = (pair[0], pair[1]);
                    if redundant.contains(a) || redundant.contains(b) {
                        continue;
                    }
                    let diff = a.clone() - b;
                    if diff.as_i64().is_some_and(|i| i >= 0)
                        || scope.prove_positive_or_zero_with_extra(&diff, extra)
                    {
                        redundant.insert(a.clone());
                    }
                }
                flatten.retain(|t| !redundant.contains(t));
                if flatten.len() == 0 {
                    i64::MAX.to_dim()
                } else if flatten.len() == 1 {
                    flatten.into_iter().next().unwrap()
                } else {
                    Min(flatten)
                }
            }
            Max(terms) => {
                let mut flatten: Vec<TDim> = terms
                    .into_iter()
                    .map(|t| t.simplify_rec(scope, scenario, extra))
                    .flat_map(|t| if let Max(t) = t { t } else { vec![t] })
                    .filter(|t| t != &Val(i64::MIN))
                    .sorted_by(tdim_lexi_order)
                    .dedup()
                    .collect();
                #[allow(clippy::mutable_key_type)]
                let mut redundant = HashSet::<TDim>::default();
                for pair in flatten.iter().permutations(2) {
                    let (a, b) = (pair[0], pair[1]);
                    if redundant.contains(a) || redundant.contains(b) {
                        continue;
                    }
                    let diff = a.clone() - b;
                    if diff.as_i64().is_some_and(|i| i >= 0)
                        || scope.prove_positive_or_zero_with_extra(&diff, extra)
                    {
                        redundant.insert(b.clone());
                    }
                }
                flatten.retain(|t| !redundant.contains(t));
                if flatten.len() == 0 {
                    i64::MIN.to_dim()
                } else if flatten.len() == 1 {
                    flatten.into_iter().next().unwrap()
                } else {
                    Max(flatten)
                }
            }
            Sym(s) => scope
                .assertions(scenario)
                .find_map(|a| match a {
                    Assertion::Eq(Sym(sym), v) if sym == &s => Some(v.clone()),
                    _ => None,
                })
                .unwrap_or(Sym(s)),
            Val(_) => self,
            Ge(a, b) => {
                let a = a.simplify_rec(scope, scenario, extra);
                let b = b.simplify_rec(scope, scenario, extra);
                match (&a, &b) {
                    (Val(av), Val(bv)) => Val(if av >= bv { 1 } else { 0 }),
                    _ => {
                        let diff = a.clone() - b.clone();
                        if scope.prove_positive_or_zero_with_extra(&diff, extra) {
                            Val(1)
                        } else if scope
                            .prove_strict_positive_with_extra(&(b.clone() - a.clone()), extra)
                        {
                            Val(0)
                        } else {
                            Ge(b!(a), b!(b))
                        }
                    }
                }
            }
            Eq(a, b) => {
                let a = a.simplify_rec(scope, scenario, extra);
                let b = b.simplify_rec(scope, scenario, extra);
                match (&a, &b) {
                    (Val(av), Val(bv)) => Val(if av == bv { 1 } else { 0 }),
                    _ => {
                        let diff = a.clone() - b.clone();
                        if scope.prove_strict_positive_with_extra(&diff, extra)
                            || scope
                                .prove_strict_positive_with_extra(&(b.clone() - a.clone()), extra)
                        {
                            Val(0)
                        } else {
                            // When one side is 0 or 1 and the other is
                            // provably in [0,1], reduce to boolean algebra:
                            //   Eq(expr, 0) → 1 - expr
                            //   Eq(expr, 1) → expr
                            let boolean_case = match (&a, &b) {
                                (Val(0), e) | (e, Val(0)) => Some((e, false)),
                                (Val(1), e) | (e, Val(1)) => Some((e, true)),
                                _ => None,
                            };
                            if let Some((expr, equals_one)) = boolean_case
                                && scope.prove_positive_or_zero_with_extra(expr, extra)
                                && scope.prove_positive_or_zero_with_extra(
                                    &(Val(1) - expr.clone()),
                                    extra,
                                )
                            {
                                return if equals_one {
                                    expr.clone()
                                } else {
                                    (Val(1) - expr.clone()).simplify_rec(scope, scenario, extra)
                                };
                            }
                            Eq(b!(a), b!(b))
                        }
                    }
                }
            }
        }
    }

    pub(super) fn inclusive_bound(&self, scope: &SymbolScopeData, upper: bool) -> Option<i64> {
        use self::TDim::*;
        match self {
            Val(n) => Some(*n),
            Sym(_) => {
                if upper {
                    scope
                        .all_assertions()
                        .iter()
                        .filter_map(|assert| match &assert {
                            Assertion::LT(left, right)
                                if left == self && right.as_i64().is_some() =>
                            {
                                Some(right.as_i64().unwrap() - 1)
                            }
                            Assertion::LTE(left, right)
                                if left == self && right.as_i64().is_some() =>
                            {
                                Some(right.as_i64().unwrap())
                            }
                            _ => None,
                        })
                        .min()
                } else {
                    scope
                        .all_assertions()
                        .iter()
                        .filter_map(|assert| match &assert {
                            Assertion::GT(left, right)
                                if left == self && right.as_i64().is_some() =>
                            {
                                Some(right.as_i64().unwrap() + 1)
                            }
                            Assertion::GTE(left, right)
                                if left == self && right.as_i64().is_some() =>
                            {
                                Some(right.as_i64().unwrap())
                            }
                            _ => None,
                        })
                        .max()
                }
            }
            Add(terms) => {
                let mut bound: i64 = 0;
                for t in terms {
                    {
                        let b = t.inclusive_bound(scope, upper)?;
                        bound = bound.checked_add(b)?;
                    }
                }
                Some(bound)
            }
            MulInt(p, a) => match p.cmp(&0) {
                Ordering::Equal => Some(0),
                Ordering::Greater => {
                    a.inclusive_bound(scope, upper).and_then(|x| x.checked_mul(*p))
                }
                Ordering::Less => a.inclusive_bound(scope, !upper).and_then(|x| x.checked_mul(*p)),
            },
            Mul(terms) => {
                // With every factor non-negative, the product is bounded by the product of
                // the factors' bounds on the same side.
                let mut bound: i64 = 1;
                for t in terms {
                    if t.inclusive_bound(scope, false)? < 0 {
                        return None;
                    }
                    bound = bound.checked_mul(t.inclusive_bound(scope, upper)?)?;
                }
                Some(bound)
            }
            Min(terms) if !upper => {
                // All terms must have known lower bounds; if any is unknown,
                // the Min lower bound is unknown.
                let bounds: Option<Vec<i64>> =
                    terms.iter().map(|t| t.inclusive_bound(scope, false)).collect();
                bounds.map(|b| b.into_iter().min().unwrap_or(i64::MAX))
            }
            Max(terms) if upper => {
                // All terms must have known upper bounds; if any is unknown,
                // the Max upper bound is unknown.
                let bounds: Option<Vec<i64>> =
                    terms.iter().map(|t| t.inclusive_bound(scope, true)).collect();
                bounds.map(|b| b.into_iter().max().unwrap_or(i64::MIN))
            }
            Min(terms) => terms.iter().filter_map(|t| t.inclusive_bound(scope, true)).min(),
            Max(terms) => terms.iter().filter_map(|t| t.inclusive_bound(scope, false)).max(),
            Div(a, q) => a.inclusive_bound(scope, upper)?.checked_div(*q as i64),
            Broadcast(terms) => {
                if upper {
                    Max(terms.clone()).inclusive_bound(scope, true)
                } else {
                    Min(terms.clone()).inclusive_bound(scope, false)
                }
            }
            Ge(_, _) | Eq(_, _) => {
                if upper {
                    Some(1)
                } else {
                    Some(0)
                }
            }
        }
    }

    pub fn low_inclusive_bound(&self) -> Option<i64> {
        if let TDim::Val(v) = self {
            return Some(*v);
        }
        let scope = self.find_scope()?;
        let data = scope.0.lock();
        let data = data.borrow();
        self.inclusive_bound(&data, false)
    }

    pub fn high_inclusive_bound(&self) -> Option<i64> {
        if let TDim::Val(v) = self {
            return Some(*v);
        }
        let scope = self.find_scope()?;
        let data = scope.0.lock();
        let data = data.borrow();
        self.inclusive_bound(&data, true)
    }

    pub fn prove_positive_or_zero(&self) -> bool {
        if let TDim::Val(v) = self {
            return *v >= 0;
        }
        let Some(scope) = self.find_scope() else { return false };
        let data = scope.0.lock();
        let data = data.borrow();
        data.prove_positive_or_zero(self)
    }

    pub fn prove_strict_positive(&self) -> bool {
        if let TDim::Val(v) = self {
            return *v > 0;
        }
        (self.clone() - 1).prove_positive_or_zero()
    }

    pub fn prove_negative_or_zero(&self) -> bool {
        if let TDim::Val(v) = self {
            return *v <= 0;
        }
        self.clone().neg().prove_positive_or_zero()
    }

    pub fn prove_strict_negative(&self) -> bool {
        if let TDim::Val(v) = self {
            return *v < 0;
        }
        self.clone().neg().prove_strict_positive()
    }

    /// Least common multiple of two `TDim`s when both reduce to positive
    /// integers.
    ///
    /// Returns `Val(0)` if either operand is `0`, and `None` if either is
    /// symbolic, negative, or if the LCM would overflow `i64`. Callers
    /// that need a safe answer for symbolic operands should fall back at
    /// the call site.
    pub fn lcm(&self, other: &TDim) -> Option<TDim> {
        match (self.as_i64(), other.as_i64()) {
            (Some(a), Some(b)) if a > 0 && b > 0 => {
                let g = (a as u64).gcd(&(b as u64));
                let l = (a as u64 / g).saturating_mul(b as u64);
                if l > i64::MAX as u64 { None } else { Some(TDim::Val(l as i64)) }
            }
            (Some(0), _) | (_, Some(0)) => Some(TDim::Val(0)),
            _ => None,
        }
    }

    pub fn gcd(&self) -> u64 {
        use self::TDim::*;
        match self {
            Val(v) => v.unsigned_abs(),
            Sym(_) => 1,
            Add(terms) => {
                let (head, tail) = terms.split_first().unwrap();
                tail.iter().fold(head.gcd(), |a, b| a.gcd(&b.gcd()))
            }
            MulInt(p, a) => a.gcd().saturating_mul(p.unsigned_abs()),
            Mul(terms) => terms.iter().map(|t| t.gcd()).fold(1u64, |a, b| a.saturating_mul(b)),
            Min(terms) => terms.iter().map(|t| t.gcd()).reduce(|a, b| a.gcd(&b)).unwrap(),
            Max(terms) => terms.iter().map(|t| t.gcd()).reduce(|a, b| a.gcd(&b)).unwrap(),
            Div(_, 0) => 1,
            Div(a, q) => {
                if a.gcd() % *q == 0 {
                    a.gcd() / *q
                } else {
                    1
                }
            }
            Broadcast(terms) => terms.iter().map(|t| t.gcd()).reduce(|a, b| a.gcd(&b)).unwrap_or(1),
            Ge(_, _) | Eq(_, _) => 1,
        }
    }

    fn div(&self, d: u64) -> TDim {
        use self::TDim::*;
        if d == 1 {
            return self.clone();
        }
        match self {
            Val(v) => Val(v / d as i64),
            Sym(_) => panic!(),
            Add(terms) => Add(terms.iter().map(|t| t.div(d)).collect()),
            Min(terms) => Min(terms.iter().map(|t| t.div(d)).collect()),
            Max(terms) => Max(terms.iter().map(|t| t.div(d)).collect()),
            Broadcast(terms) => Broadcast(terms.iter().map(|t| t.div(d)).collect()),
            Mul(_) => Div(Box::new(self.clone()), d),
            MulInt(p, a) => {
                if *p == d as i64 {
                    (**a).clone()
                } else {
                    let gcd = p.unsigned_abs().gcd(&d);
                    MulInt(p / gcd as i64, b!(a.div(d / gcd)))
                }
            }
            Div(a, q) => Div(a.clone(), q * d),
            Ge(_, _) | Eq(_, _) => Div(Box::new(self.clone()), d),
        }
    }

    pub fn div_ceil(self, rhs: u64) -> TDim {
        TDim::Div(Box::new(Add(vec![self, Val(rhs as i64 - 1)])), rhs).reduce()
    }

    pub fn guess_slope(&self, sym: &Symbol) -> (i64, u64) {
        fn slope_rec(d: &TDim, sym: &Symbol) -> (i64, i64) {
            match d {
                Val(_) => (0, 1),
                Sym(s) => ((sym == s) as i64, 1),
                Add(terms) => terms
                    .iter()
                    .map(|d| slope_rec(d, sym))
                    .fold((0, 1), |a, b| ((a.0 * b.1 + a.1 * b.0), (b.1 * a.1))),
                Mul(terms) => terms
                    .iter()
                    .map(|d| slope_rec(d, sym))
                    .fold((1, 1), |a, b| ((a.0 * b.0), (b.1 * a.1))),
                MulInt(p, a) => {
                    let (n, d) = slope_rec(a, sym);
                    (p * n, d)
                }
                Div(a, q) => {
                    let (n, d) = slope_rec(a, sym);
                    (n, d * *q as i64)
                }
                Broadcast(terms) => slope_rec(&terms[0], sym),
                Min(terms) => slope_rec(&terms[0], sym),
                Max(terms) => slope_rec(&terms[0], sym),
                Ge(_, _) | Eq(_, _) => (0, 1),
            }
        }
        let (p, q) = slope_rec(self, sym);
        reduce_ratio(p, q)
    }

    #[allow(clippy::mutable_key_type)]
    pub fn symbols(&self) -> std::collections::HashSet<Symbol> {
        match self {
            Val(_) => maplit::hashset!(),
            Sym(s) => maplit::hashset!(s.clone()),
            Add(terms) | Mul(terms) | Broadcast(terms) | Min(terms) | Max(terms) => {
                terms.iter().fold(maplit::hashset!(), |mut set, v| {
                    set.extend(v.symbols());
                    set
                })
            }
            MulInt(_, a) => a.symbols(),
            Div(a, _) => a.symbols(),
            Ge(a, b) | Eq(a, b) => {
                let mut set = a.symbols();
                set.extend(b.symbols());
                set
            }
        }
    }

    pub fn compatible_with(&self, other: &TDim) -> bool {
        if let Some(x) = (self.clone() - other).as_i64() {
            return x == 0;
        }
        true // maybe ? :)
    }
}

pub(super) fn reduce_ratio(mut p: i64, mut q: i64) -> (i64, u64) {
    let gcd = p.abs().gcd(&q.abs());
    if gcd > 1 {
        p /= gcd;
        q /= gcd;
    }
    if q < 0 { (-p, (-q) as u64) } else { (p, q as u64) }
}

impl Zero for TDim {
    fn zero() -> Self {
        Val(0)
    }
    fn is_zero(&self) -> bool {
        matches!(self, Val(0))
    }
}

impl Default for TDim {
    fn default() -> TDim {
        Val(0)
    }
}

impl num_traits::Bounded for TDim {
    fn min_value() -> Self {
        TDim::Val(i64::MIN)
    }

    fn max_value() -> Self {
        TDim::Val(i64::MAX)
    }
}

impl num_traits::One for TDim {
    fn one() -> Self {
        TDim::Val(1)
    }
}

impl ::std::iter::Sum for TDim {
    fn sum<I: Iterator<Item = TDim>>(iter: I) -> TDim {
        iter.fold(0.into(), |a, b| a + b)
    }
}

impl<'a> ::std::iter::Sum<&'a TDim> for TDim {
    fn sum<I: Iterator<Item = &'a TDim>>(iter: I) -> TDim {
        iter.fold(0.into(), |a, b| a + b)
    }
}

impl std::iter::Product for TDim {
    fn product<I: Iterator<Item = TDim>>(iter: I) -> Self {
        iter.fold(TDim::Val(1), |a, b| a * b)
    }
}

impl<'a> ::std::iter::Product<&'a TDim> for TDim {
    fn product<I: Iterator<Item = &'a TDim>>(iter: I) -> TDim {
        iter.fold(1.into(), |a, b| a * b)
    }
}

macro_rules! from_i {
    ($i: ty) => {
        impl From<$i> for TDim {
            fn from(v: $i) -> TDim {
                TDim::Val(v as _)
            }
        }
        impl<'a> From<&'a $i> for TDim {
            fn from(v: &'a $i) -> TDim {
                TDim::Val(*v as _)
            }
        }
    };
}

from_i!(i32);
from_i!(i64);
from_i!(u64);
from_i!(isize);
from_i!(usize);

impl From<Symbol> for TDim {
    fn from(it: Symbol) -> Self {
        TDim::Sym(it)
    }
}

impl<'a> From<&'a Symbol> for TDim {
    fn from(it: &'a Symbol) -> Self {
        TDim::Sym(it.clone())
    }
}

impl ops::Neg for TDim {
    type Output = Self;
    fn neg(self) -> Self {
        match self {
            Val(v) => v.checked_neg().map(Val).unwrap_or_else(|| MulInt(-1, Box::new(Val(v)))),
            _ => TDim::MulInt(-1, Box::new(self)).reduce(),
        }
    }
}

impl<'a> ops::AddAssign<&'a TDim> for TDim {
    fn add_assign(&mut self, rhs: &'a TDim) {
        if rhs.is_zero() {
        } else if self.is_zero() {
            *self = rhs.clone();
        } else if let (Val(s), Val(o)) = (&*self, &rhs)
            && let Some(folded) = s.checked_add(*o)
        {
            *self = Val(folded);
        } else {
            *self = TDim::Add(vec![std::mem::take(self), rhs.clone()]).reduce()
        }
    }
}

impl<I> ops::AddAssign<I> for TDim
where
    I: Into<TDim>,
{
    fn add_assign(&mut self, rhs: I) {
        let rhs = rhs.into();
        if rhs.is_zero() {
        } else if self.is_zero() {
            *self = rhs;
        } else if let (Val(s), Val(o)) = (&*self, &rhs)
            && let Some(folded) = s.checked_add(*o)
        {
            *self = Val(folded);
        } else {
            *self = TDim::Add(vec![std::mem::take(self), rhs]).reduce()
        }
    }
}

impl<I> ops::Add<I> for TDim
where
    I: Into<TDim>,
{
    type Output = Self;
    fn add(mut self, rhs: I) -> Self {
        self += rhs;
        self
    }
}

impl<'a> ops::Add<&'a TDim> for TDim {
    type Output = Self;
    fn add(mut self, rhs: &'a TDim) -> Self {
        self += rhs;
        self
    }
}

#[allow(clippy::suspicious_op_assign_impl)]
impl<'a> ops::SubAssign<&'a TDim> for TDim {
    fn sub_assign(&mut self, rhs: &'a TDim) {
        if rhs.is_zero() {
        } else if self.is_zero() {
            *self = rhs.clone().neg();
        } else if let (Val(s), Val(o)) = (&*self, &rhs)
            && let Some(folded) = s.checked_sub(*o)
        {
            *self = Val(folded);
        } else {
            *self = TDim::Add(vec![std::mem::take(self), rhs.clone().neg()]).reduce()
        }
    }
}

impl<I> ops::SubAssign<I> for TDim
where
    I: Into<TDim>,
{
    fn sub_assign(&mut self, rhs: I) {
        let rhs = rhs.into();
        if rhs.is_zero() {
        } else if self.is_zero() {
            *self = rhs.neg();
        } else if let (Val(s), Val(o)) = (&*self, &rhs)
            && let Some(folded) = s.checked_sub(*o)
        {
            *self = Val(folded);
        } else {
            *self = TDim::Add(vec![std::mem::take(self), rhs.neg()]).reduce()
        }
    }
}

impl<I> ops::Sub<I> for TDim
where
    I: Into<TDim>,
{
    type Output = Self;
    fn sub(mut self, rhs: I) -> Self {
        self -= rhs;
        self
    }
}

impl<'a> ops::Sub<&'a TDim> for TDim {
    type Output = Self;
    fn sub(mut self, rhs: &'a TDim) -> Self {
        self -= rhs;
        self
    }
}

impl<I: Into<TDim>> ops::MulAssign<I> for TDim {
    fn mul_assign(&mut self, rhs: I) {
        let rhs = rhs.into();
        if self.is_one() {
            *self = rhs
        } else if rhs.is_one() {
        } else {
            *self = TDim::Mul(vec![rhs, std::mem::take(self)]).reduce()
        }
    }
}

impl<'a> ops::MulAssign<&'a TDim> for TDim {
    fn mul_assign(&mut self, rhs: &'a TDim) {
        if self.is_one() {
            *self = rhs.clone()
        } else if rhs.is_one() {
        } else {
            *self = TDim::Mul(vec![std::mem::take(self), rhs.clone()]).reduce()
        }
    }
}

impl<I: Into<TDim>> ops::Mul<I> for TDim {
    type Output = Self;
    fn mul(mut self, rhs: I) -> Self {
        self *= rhs.into();
        self
    }
}

impl<'a> ops::Mul<&'a TDim> for TDim {
    type Output = Self;
    fn mul(mut self, rhs: &'a TDim) -> Self {
        self *= rhs;
        self
    }
}

impl<I: AsPrimitive<u64> + PrimInt> ops::DivAssign<I> for TDim {
    fn div_assign(&mut self, rhs: I) {
        *self = TDim::Div(Box::new(std::mem::take(self)), rhs.as_()).reduce()
    }
}

impl<I: AsPrimitive<u64> + PrimInt> ops::Div<I> for TDim {
    type Output = Self;
    fn div(mut self, rhs: I) -> Self {
        self /= rhs.as_();
        self
    }
}

impl<I: AsPrimitive<u64> + PrimInt> ops::RemAssign<I> for TDim {
    fn rem_assign(&mut self, rhs: I) {
        *self += -(self.clone() / rhs.as_() * rhs.as_());
    }
}

impl<I: AsPrimitive<u64> + PrimInt> ops::Rem<I> for TDim {
    type Output = Self;
    fn rem(mut self, rhs: I) -> Self {
        self %= rhs;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dimension divided by zero stays unevaluated: evaluating it is an error, never a panic.
    #[test]
    fn div_by_zero_does_not_evaluate() {
        let scope = SymbolScope::default();
        let x = scope.sym("x");
        let values = SymbolValues::default().with(&x, 4);
        for dim in [TDim::from(x.clone()) / 0u64, TDim::Val(4) / 0u64, (TDim::from(x) + 3) / 0u64] {
            assert_eq!(dim.maybe_eval_to_i64(&values), None, "{dim}");
            assert!(dim.eval_to_i64(&values).is_err(), "{dim}");
            assert!(dim.to_i64().is_err(), "{dim}");
        }
    }

    macro_rules! b( ($e:expr) => { Box::new($e) } );

    lazy_static::lazy_static! {
        static ref table: SymbolScope = SymbolScope::default();
        static ref A: Symbol = table.sym("a");
        static ref B: Symbol = table.sym("b");
        static ref C: Symbol = table.sym("c");
        static ref D: Symbol = table.sym("d");
        static ref E: Symbol = table.sym("e");
    }

    fn neg(a: &TDim) -> TDim {
        mul(-1, a)
    }

    fn add(a: &TDim, b: &TDim) -> TDim {
        TDim::Add(vec![a.clone(), b.clone()])
    }

    fn mul(a: i64, b: &TDim) -> TDim {
        TDim::MulInt(a, b![b.clone()])
    }

    fn div(a: &TDim, b: u64) -> TDim {
        TDim::Div(b!(a.clone()), b)
    }

    #[test]
    fn reduce_add() {
        assert_eq!(add(&A.to_dim(), &neg(&A.to_dim())).reduce(), Val(0))
    }

    #[test]
    fn max_low_bound_from_any_term() {
        let a = A.to_dim();
        let pad = TDim::Max(vec![Val(0), a.clone() - 4]);
        assert_eq!(pad.low_inclusive_bound(), Some(0));
        assert!(pad.prove_positive_or_zero());
        let crop = TDim::Min(vec![Val(4), a]);
        assert_eq!(crop.high_inclusive_bound(), Some(4));
    }

    #[test]
    fn lcm_basic() {
        assert_eq!(Val(16).lcm(&Val(32)), Some(Val(32)));
        assert_eq!(Val(32).lcm(&Val(16)), Some(Val(32)));
        assert_eq!(Val(6).lcm(&Val(8)), Some(Val(24)));
        assert_eq!(Val(7).lcm(&Val(7)), Some(Val(7)));
        // Symbolic: not computable; callers fall back.
        assert_eq!(Val(16).lcm(&A.to_dim()), None);
    }

    #[test]
    fn reduce_neg_mul() {
        assert_eq!(neg(&mul(2, &A.to_dim())).reduce(), mul(-2, &A.to_dim()))
    }

    #[test]
    fn reduce_cplx_ex_2() {
        assert_eq!(
            add(
                &add(&Val(-4), &mul(-2, &div(&A.to_dim(), 4))),
                &mul(-2, &mul(-1, &div(&A.to_dim(), 4)))
            )
            .reduce(),
            Val(-4)
        )
    }

    #[test]
    fn reduce_cplx_ex_3() {
        assert_eq!(div(&MulInt(1, b!(MulInt(4, b!(A.to_dim())))), 4).reduce(), A.to_dim())
    }

    #[test]
    fn reduce_cplx_ex_4() {
        // (S+1)/2 + (1-S)/2 == 1
        assert_eq!(
            add(&div(&add(&A.to_dim(), &Val(1)), 2), &div(&add(&neg(&A.to_dim()), &Val(1)), 2))
                .reduce(),
            1.into()
        );
    }

    #[test]
    fn reduce_mul_mul_1() {
        assert_eq!(mul(3, &mul(2, &A.to_dim())).reduce(), mul(6, &A.to_dim()))
    }

    #[test]
    fn reduce_mul_mul_2() {
        assert_eq!(mul(-2, &mul(-1, &A.to_dim())).reduce(), mul(2, &A.to_dim()))
    }

    #[test]
    fn reduce_mul_div_1() {
        assert_eq!(mul(2, &div(&mul(-1, &A.to_dim()), 3)).reduce(), mul(-2, &div(&A.to_dim(), 3)))
    }

    #[test]
    fn const_and_add() {
        let e: TDim = 2i64.into();
        assert_eq!(e.eval(&SymbolValues::default()).to_i64().unwrap(), 2);
        let e: TDim = TDim::from(2) + 3;
        assert_eq!(e.eval(&SymbolValues::default()).to_i64().unwrap(), 5);
        let e: TDim = TDim::from(2) - 3;
        assert_eq!(e.eval(&SymbolValues::default()).to_i64().unwrap(), -1);
        let e: TDim = -TDim::from(2);
        assert_eq!(e.eval(&SymbolValues::default()).to_i64().unwrap(), -2);
    }

    #[test]
    fn substitution() {
        let a: TDim = A.to_dim();
        assert_eq!(a.eval(&SymbolValues::default().with(&A, 2)).to_i64().unwrap(), 2);
        let e = a + 3;
        assert_eq!(e.eval(&SymbolValues::default().with(&A, 2)).to_i64().unwrap(), 5);
    }

    #[test]
    fn reduce_adds() {
        let e: TDim = TDim::from(2) + 1;
        assert_eq!(e, TDim::from(3));
        let e: TDim = TDim::from(3) + 2;
        assert_eq!(e, TDim::from(5));
        let e: TDim = TDim::from(3) + 0;
        assert_eq!(e, TDim::from(3));
        let e: TDim = TDim::from(3) + 2 + 1;
        assert_eq!(e, TDim::from(6));
    }

    #[test]
    fn reduce_muls() {
        let e: TDim = Val(1) * A.to_dim();
        assert_eq!(e, A.to_dim());
        let e: TDim = A.to_dim() * &B.to_dim() * 1;
        assert_eq!(e, A.to_dim() * &B.to_dim());
    }

    #[test]
    fn reduce_divs() {
        let e: TDim = TDim::from(2) / 1;
        assert_eq!(e, TDim::from(2));
        let e: TDim = TDim::from(3) / 2;
        assert_eq!(e, TDim::from(1));
        let e: TDim = TDim::from(3) % 2;
        assert_eq!(e, TDim::from(1));
        let e: TDim = TDim::from(5) / 2;
        assert_eq!(e, TDim::from(2));
        let e: TDim = TDim::from(5) % 2;
        assert_eq!(e, TDim::from(1));
    }

    #[test]
    fn reduce_div_bug_0() {
        let e1: TDim = (A.to_dim() + 23) / 2 - 1;
        let e2: TDim = (A.to_dim() + 21) / 2;
        assert_eq!(e1, e2);
    }

    #[test]
    fn reduce_div_bug_1() {
        let e1: TDim = (A.to_dim() + -1) / 2;
        let e2: TDim = (A.to_dim() + 1) / 2 - 1;
        assert_eq!(e1, e2);
    }

    #[test]
    fn reduce_div_bug_2() {
        let e1: TDim = ((A.to_dim() + 1) / 2 + 1) / 2;
        let e2: TDim = (A.to_dim() + 3) / 4;
        assert_eq!(e1, e2);
    }

    #[test]
    fn divide_multiple_plus_remainder() {
        // (k·X + r)/k → X under truncating division when 0 ≤ r < k AND X ≥ 0.
        let scope = SymbolScope::default().with_assertion("S>=0").unwrap();
        let s = scope.sym("S");

        // (2S+1)/2 → S
        let e: TDim = (s.to_dim() * 2 + 1) / 2;
        assert_eq!(e.simplify(), s.to_dim());

        // -1 + (2S+1)/2 → S - 1
        let e: TDim = (s.to_dim() * 2 + 1) / 2 - 1;
        assert_eq!(e.simplify(), s.to_dim() - 1);

        // (2S-1)/2 → S - 1   (Val rule extracts -1 first, then our rule)
        let e: TDim = (s.to_dim() * 2 - 1) / 2;
        assert_eq!(e.simplify(), s.to_dim() - 1);

        // (4S+3)/2 → 2S + 1   (Val rule extracts 1 = 3/2, then our rule on (4S+1)/2 → 2S)
        let e: TDim = (s.to_dim() * 4 + 3) / 2;
        assert_eq!(e.simplify(), s.to_dim() * 2 + 1);
    }

    #[test]
    fn divide_multiple_plus_remainder_no_assertion() {
        // Without an X≥0 assertion the (k·X+c)/k → X identity does NOT hold
        // (X=-1, k=2, c=1 gives -1/2=0 ≠ X under truncating division). The
        // wiggle Div arm used to emit that variant unconditionally; reduce()
        // would then pick it on cost. Now wiggle skips the variant when the
        // remainder bucket contains a Val, leaving only the sound rule
        // gated on prove_positive_or_zero in simplify_rec.
        let scope = SymbolScope::default();
        let s = scope.sym("S");
        let e: TDim = (s.to_dim() * 2 + 1) / 2;
        assert_ne!(e.simplify(), s.to_dim());
    }

    #[test]
    fn modulo_div_is_zero() {
        // (Y − q·(Y/q)) / q = 0 for any Y and any q — the modulo remainder
        // divided by the modulus is always zero under truncating division.
        let scope = SymbolScope::default();
        let s = scope.sym("S");
        // Simple case: (S - 2*(S/2)) / 2 = (S mod 2) / 2 = 0
        let e: TDim = (s.to_dim() - s.to_dim() / 2 * 2) / 2;
        assert_eq!(e.simplify(), TDim::Val(0));
        // Composite case: ((S+1) - 2*((S+1)/2)) / 2 = 0
        // This is the exact pattern from SameUpper conv padding.
        let a = s.to_dim() + 1;
        let e2: TDim = (a.clone() - a.clone() / 2 * 2) / 2;
        assert_eq!(e2.simplify(), TDim::Val(0));
    }

    #[test]
    fn reduce_div_bug_3() {
        let e1: TDim = (A.to_dim() / 2) * -4;
        let e2: TDim = (A.to_dim() / 2) * -4 / 1;
        assert_eq!(e1, e2);
    }

    #[test]
    fn reduce_mul_div() {
        let e: TDim = A.to_dim() * 2 / 2;
        assert_eq!(e, A.to_dim());
    }

    #[test]
    fn expand_polynomial_two_add_factors() {
        // (a + 2*a*b) * (1 + b)  ==poly==  a * (1 + b) * (1 + 2*b)
        // Both fully expand to a + 3*a*b + 2*a*b*b.  We don't auto-expand in
        // simplify (it would block maybe_div on factored-form denominators),
        // but expand_polynomial does, and Reshape uses it for volume checks.
        let a = A.to_dim();
        let b = B.to_dim();
        let lhs = (a.clone() + a.clone() * &b * 2) * (TDim::from(1) + &b);
        let rhs = a.clone() * (TDim::from(1) + &b) * (TDim::from(1) + b.clone() * 2);
        assert_eq!(lhs.expand_polynomial(), rhs.expand_polynomial());
    }

    #[test]
    fn reduce_div_mul() {
        let e: TDim = A.to_dim() / 2 * 2;
        assert_ne!(e, A.to_dim());
    }

    #[test]
    fn reduce_add_div() {
        let e: TDim = A.to_dim() / 2 + 1;
        assert_eq!(e, ((A.to_dim() + 2) / 2));
    }

    #[test]
    fn reduce_neg_mul_() {
        let e: TDim = TDim::from(1) - A.to_dim() * 2;
        assert_eq!(e, TDim::from(1) + A.to_dim() * -2);
    }

    #[test]
    fn reduce_add_rem_1() {
        assert_eq!(((A.to_dim() + 4) % 2), (A.to_dim() % 2));
    }

    #[test]
    fn reduce_add_rem_2() {
        assert_eq!(((A.to_dim() - 4) % 2), (A.to_dim() % 2));
    }

    #[test]
    fn reduce_rem_div() {
        let e: TDim = A.to_dim() % 2 / 2;
        assert_eq!(e, TDim::from(0));
    }

    #[test]
    fn conv2d_ex_1() {
        let e = (TDim::from(1) - 1 + 1).div_ceil(1);
        assert_eq!(e, TDim::from(1));
    }

    #[test]
    fn conv2d_ex_2() {
        let e = (A.to_dim() - 3 + 1).div_ceil(1);
        assert_eq!(e, A.to_dim() + -2);
    }

    #[test]
    fn extract_int_gcd_from_muls() {
        let term = (A.to_dim() + 1) / 4;
        let mul = (term.clone() * 24 - 24) * (term.clone() * 2 - 2);
        let target = (term.clone() - 1) * (term.clone() - 1) * 48;
        assert_eq!(mul, target);
    }

    #[test]
    fn equality_of_muls() {
        let term = (A.to_dim() + 1) / 4;
        let mul1 = (term.clone() * 2 - 3) * (term.clone() - 1);
        let mul2 = (term.clone() - 1) * (term.clone() * 2 - 3);
        assert_eq!(mul1, mul2);
    }

    #[test]
    fn factorize_complex_expr_times_int() {
        let term = (A.to_dim() + 1) / 4;
        let e = term.clone() * 2 - &term - 1;
        assert_eq!(e, term - 1);
    }

    #[test]
    fn broadcast_over_min() {
        // assuming a>0, b>0 then a#min(a,b) can be replaced by a
        // proof:
        //    if b == 1 => min(a,b)=1 => a#1=a => ok
        //    if a <= b => min(a,b)=a => ok
        //    if 1 < B < A => expression was invalid, we're generalizing over the non-domain and ignoring the constraint
        for a in 1..5 {
            for b in 1..5 {
                if b > 1 && a > b {
                    assert!(a.broadcast(a.min(b)).is_err());
                } else {
                    assert_eq!(a.broadcast(a.min(b)).unwrap(), a);
                }
            }
        }
    }

    #[test]
    fn min_ints_1() {
        assert_eq!(2.to_dim().mini(1.to_dim()), 1.to_dim());
    }

    #[test]
    fn min_ints_2() {
        assert_eq!(1.to_dim().mini(2.to_dim()), 1.to_dim());
    }

    #[test]
    fn min_same() {
        assert_eq!(A.to_dim().mini(A.to_dim()), A.to_dim());
    }

    #[test]
    fn min_noop() {
        assert_eq!(A.to_dim().mini(1.to_dim()), A.to_dim().mini(1.to_dim()));
    }

    #[test]
    fn min_diff_1() {
        assert_eq!((A.to_dim() + 1).mini(A.to_dim() + 2), A.to_dim() + 1);
    }

    #[test]
    fn slope_0() {
        assert_eq!(12.to_dim().guess_slope(&A), (0, 1));
    }

    #[test]
    fn slope_1() {
        assert_eq!(A.to_dim().guess_slope(&A), (1, 1));
    }

    #[test]
    fn slope_2() {
        assert_eq!((A.to_dim() * 2).guess_slope(&A), (2, 1));
    }

    #[test]
    fn slope_3() {
        assert_eq!((A.to_dim() * 2 + A.to_dim() / 2).guess_slope(&A), (5, 2));
    }

    #[test]
    fn slope_4() {
        assert_eq!((A.to_dim()).guess_slope(&B), (0, 1));
    }

    #[test]
    fn slope_5() {
        assert_eq!((A.to_dim() + 1).guess_slope(&A), (1, 1));
        assert_eq!((A.to_dim() + 1).guess_slope(&B), (0, 1));
    }

    #[test]
    fn slope_6() {
        assert_eq!((A.to_dim() + 1).guess_slope(&A), (1, 1));
        assert_eq!((A.to_dim() + B.to_dim()).guess_slope(&B), (1, 1));
    }

    #[test]
    fn min_0() -> TractResult<()> {
        let symbols = SymbolScope::default();
        assert_eq!(
            symbols.parse_tdim("min(S+3, S+2)").unwrap().simplify(),
            symbols.parse_tdim("S+2").unwrap(),
        );
        Ok(())
    }

    #[test]
    fn commutative_mul_parens() -> TractResult<()> {
        let symbols = SymbolScope::default();
        assert_eq!(
            symbols.parse_tdim("A*(B*C)").unwrap().simplify(),
            symbols.parse_tdim("(B*A)*C").unwrap().simplify(),
        );
        Ok(())
    }

    #[test]
    fn commutative_in_nemo_parakeet_model() -> TractResult<()> {
        let symbols = SymbolScope::default();
        assert_eq!(
            symbols
                .parse_tdim("8*(1+-1*max(0,5000+-1*(S+7)/8)+max(0,4999+(S+7)/8))*((B)*((S+7)/8))")
                .unwrap()
                .simplify(),
            symbols
                .parse_tdim("8*((B)*(1+-1*max(0,5000+-1*(S+7)/8)+max(0,4999+(S+7)/8)))*((S+7)/8)")
                .unwrap()
                .simplify(),
        );
        Ok(())
    }

    #[test]
    fn commutative_mul_parens_deep() -> TractResult<()> {
        let symbols = SymbolScope::default();
        let deep_tdim = Mul(vec![
            Mul(vec![Mul(vec![Mul(vec![A.to_dim(), B.to_dim()]), C.to_dim()]), D.to_dim()]),
            E.to_dim(),
        ])
        .simplify();
        assert_eq!(deep_tdim, symbols.parse_tdim("a*b*c*d*e").unwrap().simplify());
        Ok(())
    }

    // ---- Tests for new comparison/not TDim variants ----

    #[test]
    fn ge_concrete_true() {
        assert_eq!(Ge(b!(Val(5)), b!(Val(3))).reduce(), Val(1));
    }

    #[test]
    fn ge_concrete_false() {
        assert_eq!(Ge(b!(Val(2)), b!(Val(3))).reduce(), Val(0));
    }

    #[test]
    fn lt_concrete_true() {
        // Lt(2,3) normalizes to Ge(3, 2+1) = Ge(3, 3)
        assert_eq!(Ge(b!(Val(3)), b!(Val(3))).reduce(), Val(1));
    }

    #[test]
    fn lt_concrete_false() {
        // Lt(5,3) normalizes to Ge(3, 5+1) = Ge(3, 6)
        assert_eq!(Ge(b!(Val(3)), b!(Val(6))).reduce(), Val(0));
    }

    #[test]
    fn eq_concrete_true() {
        assert_eq!(Eq(b!(Val(3)), b!(Val(3))).reduce(), Val(1));
    }

    #[test]
    fn eq_concrete_false() {
        assert_eq!(Eq(b!(Val(3)), b!(Val(4))).reduce(), Val(0));
    }

    #[test]
    fn not_val_0() {
        // not(0) = 1 - 0 = 1
        assert_eq!((Val(1) - Val(0)).reduce(), Val(1));
    }

    #[test]
    fn not_val_1() {
        // not(1) = 1 - 1 = 0
        assert_eq!((Val(1) - Val(1)).reduce(), Val(0));
    }

    #[test]
    fn not_lt_becomes_ge() {
        // not(Lt(x1, T)) = 1 - Ge(T, x1+1); check it evaluates correctly at boundary
        let s = SymbolScope::default();
        let t = s.sym("T");
        let x1 = s.sym("x1");
        // at x1 = T (boundary), Ge(T, T+1) = 0, so 1 - 0 = 1 (not-lt is true when x1 >= T)
        let expr = Val(1) - Ge(b!(Sym(t.clone())), b!(Sym(x1.clone()) + Val(1)));
        let at_boundary = expr.substitute(&x1, &Sym(t.clone())).unwrap().simplify();
        assert_eq!(at_boundary, Val(1));
    }

    #[test]
    fn product_assertion_does_not_prove_its_negation() {
        // The slope of MH * MW in MH is not linear: an assertion on the product
        // must not let -MH * MW >= 0, nor min(10, 10 + MH * MW) pick the larger.
        let s = SymbolScope::default();
        for assertion in ["MH >= 1", "MW >= 1", "MH * MW >= 1"] {
            s.add_assertion(assertion).unwrap();
        }
        let product = Sym(s.sym("MH")) * Sym(s.sym("MW"));
        assert!(!(-product.clone()).prove_positive_or_zero());
        let larger = Val(10) + product;
        assert_ne!(Min(vec![Val(10), larger.clone()]).simplify(), larger);
    }

    #[test]
    fn eq_with_assertion_proves_false() {
        // Eq(T, 0) should reduce to Val(0) when T >= 1
        let s = SymbolScope::default();
        s.add_assertion("T >= 1").unwrap();
        let t = s.sym("T");
        let expr = Eq(b!(Sym(t)), b!(Val(0)));
        assert_eq!(expr.simplify(), Val(0));
    }

    #[test]
    fn ge_coord_at_extremes() {
        // Ge(x1, T) should not simplify without coordinate substitution
        let s = SymbolScope::default();
        s.add_assertion("T >= 1").unwrap();
        let t = s.sym("T");
        let x1 = s.sym("x1");
        let expr = Ge(b!(Sym(x1.clone())), b!(Sym(t.clone())));
        // simplify() alone can't prove this false (x1 could be > T)
        // but with coordinate substitution (x1 = T-1), Ge(T-1, T) = 0
        let at_max = expr.substitute(&x1, &(Sym(t.clone()) - Val(1))).unwrap().simplify();
        assert_eq!(at_max, Val(0));
    }

    #[test]
    fn eval_to_i64_new_variants() {
        use super::super::sym::SymbolValues;
        let sv = SymbolValues::default();
        assert_eq!(Ge(b!(Val(5)), b!(Val(3))).eval_to_i64(&sv).unwrap(), 1);
        assert_eq!(Ge(b!(Val(3)), b!(Val(5))).eval_to_i64(&sv).unwrap(), 0);
        assert_eq!(Eq(b!(Val(3)), b!(Val(3))).eval_to_i64(&sv).unwrap(), 1);
        assert_eq!(Eq(b!(Val(3)), b!(Val(4))).eval_to_i64(&sv).unwrap(), 0);
    }

    #[test]
    fn eq_boolean_simplifies() {
        let s = SymbolScope::default();
        s.add_assertion("cw >= 0").unwrap();
        s.add_assertion("cw <= 1").unwrap();
        let cw = s.sym("cw");
        // Eq(1 - cw, 0) → cw
        assert_eq!(Eq(b!(Val(1) - Sym(cw.clone())), b!(Val(0))).simplify(), Sym(cw.clone()));
        // Eq(cw, 0) → 1 - cw
        assert_eq!(Eq(b!(Sym(cw.clone())), b!(Val(0))).simplify(), Val(1) - Sym(cw.clone()));
        // Eq(cw, 1) → cw
        assert_eq!(Eq(b!(Sym(cw.clone())), b!(Val(1))).simplify(), Sym(cw.clone()));
        // Eq(1 - cw, 1) → 1 - cw
        assert_eq!(Eq(b!(Val(1) - Sym(cw.clone())), b!(Val(1))).simplify(), Val(1) - Sym(cw));
    }

    #[test]
    fn eq_boolean_mul_of_ge() {
        // Product of Ge terms: Ge(a,b) * Ge(c,d) is in [0,1]
        // so Eq(product, 0) should simplify to 1 - product
        let s = SymbolScope::default();
        let x = s.sym("x");
        let product =
            Mul(vec![Ge(b!(Val(2)), b!(Sym(x.clone()))), Ge(b!(Sym(x.clone())), b!(Val(0)))]);
        let eq = Eq(b!(product.clone()), b!(Val(0)));
        assert_eq!(eq.simplify(), Val(1) - product);
    }

    #[test]
    fn min_1_max_0_sym() {
        // Min(1, Max(0, X)) must not simplify away the Min when X is unconstrained.
        let s = SymbolScope::default();
        let x = s.sym("X");
        let expr = Min(vec![Val(1), Max(vec![Val(0), Sym(x)])]);
        let simplified = expr.simplify();
        eprintln!("simplified: {simplified}");
        assert!(format!("{simplified}").contains("min"), "Min dropped: {simplified}");
    }

    #[test]
    fn min_preserved_in_subtraction_parts() {
        // Test that Min([1, X]) simplifies correctly in isolation
        let s = SymbolScope::default();
        let t = s.sym("T");
        let p = s.sym("P");
        let ss = s.sym("S");

        let cum_after =
            Max(vec![Val(0), (Sym(t.clone()) + Val(1)) * Sym(p.clone()) - Sym(ss.clone())]);
        let min_after = Min(vec![Val(1), cum_after.clone()]);
        let simplified = min_after.simplify();
        eprintln!("min_after simplified: {simplified}");
        // Must contain "min" — the Min must not be dropped
        assert!(format!("{simplified}").contains("min"), "Min wrapper was dropped: {simplified}");
    }

    #[test]
    fn min_preserved_in_subtraction() {
        // min(1, X) - min(1, Y) must preserve the min() wrappers.
        // This is the pattern used by PulseV2Pad's output_facts for after-padding.
        let s = SymbolScope::default();
        let t = s.sym("T");
        let p = s.sym("P");
        let ss = s.sym("S");

        let cum_after =
            Max(vec![Val(0), (Sym(t.clone()) + Val(1)) * Sym(p.clone()) - Sym(ss.clone())]);
        let cum_before = Max(vec![Val(0), Sym(t.clone()) * Sym(p.clone()) - Sym(ss.clone())]);

        let ap = Min(vec![Val(1), cum_after.clone()]) - Min(vec![Val(1), cum_before.clone()]);
        let simplified = ap.simplify();

        // At T=1, P=4, S=3: min(1, max(0, 8-3)) - min(1, max(0, 4-3)) = 1 - 1 = 0
        use super::super::sym::SymbolValues;
        let sv = SymbolValues::default().with(&t, 1).with(&p, 4).with(&ss, 3);
        assert_eq!(simplified.eval_to_i64(&sv).unwrap(), 0, "simplified: {simplified}");

        // At T=0, P=4, S=3: min(1, max(0, 4-3)) - min(1, max(0, 0-3)) = 1 - 0 = 1
        let sv = SymbolValues::default().with(&t, 0).with(&p, 4).with(&ss, 3);
        assert_eq!(simplified.eval_to_i64(&sv).unwrap(), 1, "simplified: {simplified}");

        // At T=0, P=1, S=1: min(1, max(0, 1-1)) - min(1, max(0, 0-1)) = 0 - 0 = 0
        let sv = SymbolValues::default().with(&t, 0).with(&p, 1).with(&ss, 1);
        assert_eq!(simplified.eval_to_i64(&sv).unwrap(), 0, "simplified: {simplified}");
    }

    #[test]
    fn mul_neg_b_by_8() {
        let s = SymbolScope::default();
        let b = Sym(s.sym("B"));
        // 8*(-1*B) should equal -8*B
        let a = Mul(vec![Val(8), MulInt(-1, Box::new(b.clone()))]);
        let c = MulInt(-8, Box::new(b.clone()));
        let a_s = a.simplify();
        let c_s = c.simplify();
        assert_eq!(a_s, c_s, "8*(-1*B) should simplify the same as -8*B");
    }

    /// Encoder-pulse case: (6 + 14·S) / 8 == (3 + 7·S) / 4.
    /// Both Add terms (Val(6) and MulInt(14, S)) share factor 2 with
    /// divisor 8, so the simplifier should reduce both sides by 2.
    #[test]
    fn reduce_div_by_common_factor_with_divisor() {
        let lhs = (A.to_dim() * 14 + 6) / 8;
        let rhs = (A.to_dim() * 7 + 3) / 4;
        assert_eq!(lhs, rhs);
    }

    /// Common factor that fully divides the divisor → drop the divisor.
    /// (4·a + 8) / 4  ==  a + 2.
    #[test]
    fn reduce_div_when_factor_equals_divisor() {
        let lhs = (A.to_dim() * 4 + 8) / 4;
        let rhs = A.to_dim() + 2;
        assert_eq!(lhs, rhs);
    }

    /// No common factor → no reduction (identity check).
    /// (3 + 7·a) / 4 stays as-is (gcd(3, 7, 4) = 1).
    #[test]
    fn no_reduce_when_terms_coprime_with_divisor() {
        let e = (A.to_dim() * 7 + 3) / 4;
        // We just check it didn't reduce to something weird; the
        // canonical form is `Div(Add(...), 4)`.
        match &e {
            Div(_, q) => assert_eq!(*q, 4),
            other => panic!("expected Div(_, 4), got {other:?}"),
        }
    }

    /// Sym without an explicit `MulInt` wrapper has implicit coefficient 1.
    /// Any common factor gcd including 1 collapses to 1, so the reduction
    /// does nothing — the rule must not silently drop the Sym.
    #[test]
    fn no_reduce_when_sym_has_implicit_unit_coefficient() {
        // (a + 4) / 2 must stay non-trivial — gcd(1, 4, 2) = 1.
        let e = (A.to_dim() + 4) / 2;
        // It can simplify to other forms but it should still depend on `a`.
        // Eval at a=2 → (2+4)/2 = 3.  Eval at a=4 → (4+4)/2 = 4.
        let sv2 = SymbolValues::default().with(&A, 2);
        let sv4 = SymbolValues::default().with(&A, 4);
        assert_eq!(e.eval_to_i64(&sv2).unwrap(), 3);
        assert_eq!(e.eval_to_i64(&sv4).unwrap(), 4);
    }

    #[test]
    fn overflowing_constant_sums_stay_unfolded() {
        use super::super::sym::SymbolValues;
        let sv = SymbolValues::default();
        let sum = Val(i64::MAX) + 1;
        assert!(sum.to_i64().is_err());
        assert!(sum.eval_to_i64(&sv).is_err());
        let diff = Val(i64::MIN) - 1;
        assert!(diff.to_i64().is_err());
        assert!(diff.eval_to_i64(&sv).is_err());
        assert!((-Val(i64::MIN)).eval_to_i64(&sv).is_err());
        let back = (Val(i64::MAX) + 1 - 1).eval_to_i64(&sv);
        assert!(matches!(back, Ok(i64::MAX) | Err(_)));
    }

    #[test]
    fn overflowing_symbol_values_are_an_error() {
        use super::super::sym::SymbolValues;
        let s = SymbolScope::default();
        let n = s.sym("n");
        let twice = Sym(n.clone()) + Sym(n.clone()) + 1;
        let sv = SymbolValues::default().with(&n, i64::MAX / 2 + 1);
        assert!(twice.eval_to_i64(&sv).is_err());
        assert!(twice.eval(&sv).to_i64().is_err());
    }

    #[test]
    fn reduce_follows_new_assertions() -> TractResult<()> {
        let scope = SymbolScope::default();
        let min = Min(vec![scope.sym("s").to_dim(), Val(10)]);
        assert_eq!(min.clone().reduce(), min);
        scope.add_assertion("s<=10")?;
        assert_eq!(min.reduce(), scope.sym("s").to_dim());
        Ok(())
    }

    #[test]
    fn reduce_follows_new_scenarios() -> TractResult<()> {
        let scope = SymbolScope::default();
        let next = Add(vec![scope.sym("s").to_dim(), Val(1)]);
        assert_eq!(next.clone().reduce(), next);
        scope.add_scenario_assertion("streaming", "s==4")?;
        assert_eq!(next.reduce(), Val(5));
        Ok(())
    }

    #[test]
    fn reduce_tells_apart_symbols_of_other_scopes() {
        let (scope, other) = (SymbolScope::default(), SymbolScope::default());
        let [a, b] = ["a", "b"].map(|s| scope.sym(s));
        let [_, y] = ["x", "y"].map(|s| other.sym(s));
        Add(vec![Sym(a.clone()), Sym(y)]).reduce();
        assert_eq!(Add(vec![Sym(a), Sym(b)]).reduce().to_string(), "a+b");
    }

    #[test]
    fn reduce_tells_apart_other_forms_of_the_same_value() {
        let scope = SymbolScope::default();
        let s = scope.sym("s").to_dim();
        let forms = [Add(vec![s.clone(), s.clone()]), MulInt(2, b!(s))];
        for form in forms.iter().chain(&forms) {
            assert_eq!(form.clone().reduce(), form.clone().search_reduction());
        }
    }
}
