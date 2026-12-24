//! Auxiliary split-charge and induced-dipole dynamics for fixed-step periodic MD.
//!
//! Store the normalized transfer coordinate p_ij / sigma_ij + bias_ij as
//! a_j - a_i. This factorization leaves only one scalar per atom to propagate
//! and works when a contact appears, disappears or changes periodic image.

use super::pbc::{PbcBackend, PbcOptions};
use super::ssqe::AtomicGuess;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Context {
    pub cell: [[f64; 3]; 3],
    pub field: [f64; 3],
    pub kappa: f64,
    pub dipoles: bool,
    pub backend: PbcBackend,
    pub options: PbcOptions,
}

#[derive(Clone, Debug)]
pub(super) struct History {
    context: Context,
    pub(super) recent: VecDeque<AtomicGuess>,
    pub(super) next: Option<AtomicGuess>,
}

// Position Verlet. The half-step velocity in units of one MD step is y - previous.
// The K=5 dissipation coefficients are from https://arxiv.org/pdf/1312.1784
// (Table I). Apply the filter only after six states are available.
fn advance(y: f64, previous: f64, older: Option<[f64; 4]>, acceleration: f64) -> f64 {
    let damping = older.map_or(0.0, |[a, b, c, d]| {
        0.018 * (-6.0 * y + 14.0 * previous - 8.0 * a - 3.0 * b + 4.0 * c - d)
    });
    y + (y - previous) + acceleration + damping
}

impl History {
    pub(super) fn new(context: Context) -> Self {
        Self {
            context,
            recent: VecDeque::with_capacity(6),
            next: None,
        }
    }

    pub(super) fn candidate(&self, context: Context) -> Option<&AtomicGuess> {
        if self.context == context {
            self.next.as_ref()
        } else {
            None
        }
    }

    /// Commit only after force evaluation succeeds. The first two accurate
    /// frames initialize both position and velocity. A rejected state and
    /// its fictitious momentum must never enter the next step.
    pub(super) fn commit(
        &mut self,
        context: Context,
        restart: bool,
        evaluated: AtomicGuess,
        alpha: &[f64],
        mu_gradient: &[f64],
    ) {
        if restart || context != self.context {
            *self = Self::new(context);
        }
        let mut next = evaluated;
        let current = self.next.take().unwrap_or_else(|| next.clone());
        if let Some(previous) = self.recent.front() {
            let older = (self.recent.len() == 5).then(|| {
                [
                    &self.recent[1],
                    &self.recent[2],
                    &self.recent[3],
                    &self.recent[4],
                ]
            });
            for i in 0..next.potential.len() {
                let a = current.potential[i];
                next.potential[i] = advance(
                    a,
                    previous.potential[i],
                    older.map(|past| past.map(|f| f.potential[i])),
                    context.kappa * (next.potential[i] - a),
                );
                if context.dipoles {
                    for k in 0..3 {
                        next.mu[i][k] = advance(
                            current.mu[i][k],
                            previous.mu[i][k],
                            older.map(|past| past.map(|f| f.mu[i][k])),
                            -context.kappa * alpha[i] * mu_gradient[3 * i + k],
                        );
                    }
                }
            }
            self.next = Some(next);
        }
        self.recent.push_front(current);
        self.recent.truncate(5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verlet_advances_velocity_and_acceleration() {
        assert_eq!(advance(3.0, 2.0, Some([1.0, 0.0, -1.0, -2.0]), 0.0), 4.0);
        assert_eq!(advance(3.0, 2.0, None, -0.25), 3.75);
    }
}
