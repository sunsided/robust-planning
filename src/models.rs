//! [`Reach`](crate::Reach) models on `polyzonotope-reach`: validated reachable sets of
//! continuous-time dynamics. Needs the `reach` feature.
//!
//! [`Linear`] propagates `x' = A x + B u`, [`Nonlinear`] any
//! [`Dynamics`](polyzonotope_reach::Dynamics) `x' = f(x, u)`. Both take one input set per
//! time step as the control of an edge: the system may follow any integrable input signal
//! with values in that set during the step, so nominal inputs, input errors and
//! disturbances (as extra input columns) all go into it.
//!
//! Each time step yields two sets. The time-interval set holds every state during the step
//! and becomes one cover set of the edge. The time-point set holds every state at the end
//! of the step and starts the next one; the last becomes the edge's end set.
//!
//! ```mermaid
//! graph LR
//!     Start["initial set"] --> Step["step under input set k"]
//!     Step -->|time interval| Cover["cover set k"]
//!     Step -->|time point| Next{"more input sets?"}
//!     Next -->|yes| Step
//!     Next -->|no| End["end set"]
//!     Step -->|refused| None["None: Indeterminate"]
//! ```
//!
//! Steering is separate: pair a model with a function that picks the input sets through
//! [`WithSteering`](crate::WithSteering).
//!
//! # Collision proofs
//!
//! Off by default. With [`Linear::certify_collisions`] or [`Nonlinear::certify_collisions`],
//! a model answers [`Reach::certify_collision`](crate::Reach::certify_collision): it picks
//! one state of the root set, the one whose factor values lead to a point of a cover set
//! inside an obstacle if [`SparsePolyZonotope::intersection_witness`] finds one, and the
//! root's center otherwise. From a small box around that state it replays the path and
//! the edge with `polyzonotope-reach`'s `first_inside`, under the inputs
//! [`CollisionInputs`] selects, until a step's sets provably fit inside an obstacle. That
//! costs one reachability run over the whole path per edge that is not proven safe, and
//! only [`check_edge_certified`](crate::check_edge_certified) asks for it.

mod linear;
mod nonlinear;

pub use linear::Linear;
pub use nonlinear::Nonlinear;

use polyzonotope::{SparsePolyZonotope, Zonotope};
use polyzonotope_reach::{Collision, Step};

use crate::{Obstacles, Witness};

/// Which inputs a collision proof replays the path under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CollisionInputs {
    /// The center of every input set, held during its step: one admissible input signal.
    /// The proof then reads "the system, under this admissible input, collides", which is
    /// what `Unsafe` needs where the inputs are disturbances that may happen. The default.
    #[default]
    Nominal,
    /// The whole input set of every step: the proof reads "the system collides under every
    /// admissible input". Stronger, and found less often.
    Full,
}

/// When a model proves collisions; see [`Linear::certify_collisions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Certification {
    /// Split budget of each containment and intersection test.
    max_splits: usize,
    /// The inputs the replay runs under.
    inputs: CollisionInputs,
}

impl Certification {
    /// The input sets of the replay: every step of `path`, then those of `control`, each
    /// reduced to its center for [`CollisionInputs::Nominal`].
    fn inputs(self, path: &[Vec<Zonotope>], control: &[Zonotope]) -> Vec<Zonotope> {
        path.iter()
            .flatten()
            .chain(control)
            .map(|u| match self.inputs {
                CollisionInputs::Nominal => {
                    Zonotope::new(u.center().clone(), nalgebra::DMatrix::zeros(u.dim(), 0))
                }
                CollisionInputs::Full => u.clone(),
            })
            .collect()
    }

    /// A small box around one state of `root`: the one at the factor values of a point of
    /// a `cover` set inside an obstacle, where polyzonotope finds such a point, or the
    /// root's center. Factors of the cover set the root does not have are dropped, and the
    /// root's independent generators are taken at 0.
    fn start(
        self,
        root: &SparsePolyZonotope,
        cover: &[SparsePolyZonotope],
        obstacles: &Obstacles,
    ) -> SparsePolyZonotope {
        let found = cover.iter().find_map(|set| {
            obstacles
                .polytopes()
                .iter()
                .find_map(|o| set.intersection_witness(o, self.max_splits))
                .map(|w| (set.ids().to_vec(), w.alpha))
        });
        let alpha: Vec<f64> = root
            .ids()
            .iter()
            .map(|id| {
                found
                    .as_ref()
                    .and_then(|(ids, alpha)| ids.iter().position(|i| i == id).map(|k| alpha[k]))
                    .unwrap_or(0.0)
            })
            .collect();
        let beta = vec![0.0; root.independent_generators().ncols()];
        let point = root.point_enclosure(&alpha, &beta);

        SparsePolyZonotope::from_zonotope(&Zonotope::from_box(&point))
    }
}

/// The witness of a collision proven by a replay.
fn witness(collision: Collision) -> Witness {
    Witness {
        step: collision.step,
        obstacle: collision.obstacle,
        time: collision.time,
        enclosure: collision.enclosure,
    }
}

/// Chains one `step` per input set from `initial`, in order.
///
/// Pushes each step's time-interval set to `cover` and starts the next step from its
/// time-point set. Returns the last time-point set, or `initial` itself for no input sets
/// (with nothing pushed, which [`check_edge`](crate::check_edge) answers `Indeterminate`).
/// Returns `None` as soon as `step` refuses one, leaving the sets of the steps before it in
/// `cover`.
fn chain(
    initial: &SparsePolyZonotope,
    inputs: &[Zonotope],
    cover: &mut Vec<SparsePolyZonotope>,
    mut step: impl FnMut(&SparsePolyZonotope, &Zonotope) -> Option<Step>,
) -> Option<SparsePolyZonotope> {
    let mut set = initial.clone();

    for input in inputs {
        let Step {
            time_point,
            time_interval,
            ..
        } = step(&set, input)?;
        cover.push(time_interval);
        set = time_point;
    }

    Some(set)
}
