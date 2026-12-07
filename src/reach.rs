//! Reachable sets along one edge: the seam to the dynamics model.

use polyzonotope::SparsePolyZonotope;

use crate::{Obstacles, SafetyVerdict, Witness};

/// Over-approximates the reachable set of a system along one edge.
///
/// Implement it for your dynamics model, for example on top of `polyzonotope-reach`, whose
/// time-interval sets are cover sets and whose time-point sets are end sets. States are points in `N` dimensions; the reachable sets live in the
/// same space. Planners also need a [`Steer`](crate::Steer) implementation for
/// [`Reach::Control`]: implement it on the model, or pair the model with a steering function
/// through [`WithSteering`](crate::WithSteering).
///
/// # Contract
///
/// [`Reach::propagate`] must over-approximate: every state the real system can occupy while
/// it executes the control, including between time steps, must lie in one of the cover sets,
/// and every state it can end in must lie in the returned end set. Planners prove safety from
/// these sets only, so an under-approximation makes their proofs void. A model that cannot
/// enclose an edge, for example because its integrator refuses a step, returns `None`
/// instead of a set it has not proven.
pub trait Reach<const N: usize> {
    /// What drives the system along one edge, for example a sequence of nominal inputs.
    type Control: Clone;

    /// Propagates `initial` under `control`.
    ///
    /// Appends sets to `cover` that together contain every state on the way, from the start
    /// of the edge to its end, in time order. Returns the set of states at the end of the
    /// edge, which becomes the next edge's `initial`.
    ///
    /// Returns `None` if the model cannot enclose the whole edge. The sets it appended before
    /// giving up stay in `cover` and are still sound, but they do not reach the end of the
    /// edge, so [`check_edge`] answers [`SafetyVerdict::Indeterminate`].
    fn propagate(
        &self,
        initial: &SparsePolyZonotope,
        control: &Self::Control,
        cover: &mut Vec<SparsePolyZonotope>,
    ) -> Option<SparsePolyZonotope>;

    /// Proves that the system collides on the edge from `initial` under `control`.
    ///
    /// The hook behind [`SafetyVerdict::Unsafe`]. [`check_edge_certified`] calls it once
    /// for an edge it could not prove safe, with the `root` set of the search, the controls
    /// of the `path` from the root to the edge's start, the edge's `control` and its `cover`
    /// sets. The default returns `None`, so such edges stay
    /// [`SafetyVerdict::Indeterminate`].
    ///
    /// Return a [`Witness`] only if it is a proof: the real system, started in `root` and
    /// driven along `path` and then `control`, is inside obstacle `witness.obstacle` at
    /// every time in `witness.time`. The cover sets are over-approximations, so a cover set
    /// inside an obstacle proves nothing; replaying the path from a small box around one
    /// state of `root` does, once the replayed sets fit inside the obstacle. That is what
    /// the models of the `reach` feature do, if asked to.
    ///
    /// The witness is sanity-checked in plain `f64` (a valid obstacle index, and an
    /// enclosure of the right dimension inside that obstacle) and dropped if it fails,
    /// which keeps the verdict `Indeterminate`. That check is a guard against hook bugs,
    /// not a proof.
    fn certify_collision(
        &self,
        root: &SparsePolyZonotope,
        path: &[Self::Control],
        control: &Self::Control,
        cover: &[SparsePolyZonotope],
        obstacles: &Obstacles,
    ) -> Option<Witness> {
        let _ = (root, path, control, cover, obstacles);

        None
    }
}

/// Propagates `initial` under `control` and checks the cover against `obstacles`.
///
/// Clears `cover` first and leaves the edge's cover sets in it. Returns the verdict and the
/// end set, which is `None` exactly when [`Reach::propagate`] could not enclose the edge.
/// The verdict is [`SafetyVerdict::Safe`] only if the model enclosed the edge and every
/// cover set is proven disjoint from every obstacle, so a `Safe` verdict always comes with
/// an end set; otherwise it is [`SafetyVerdict::Indeterminate`]. An empty cover is
/// `Indeterminate` too: a model that reports no sets has not shown where the system goes.
///
/// Never [`SafetyVerdict::Unsafe`]: planners accept only `Safe` edges, so proving a
/// collision would cost them a replay for nothing. [`check_edge_certified`] asks the model
/// for that proof.
///
/// # Panics
///
/// Panics if the model's sets do not have the obstacles' dimension.
pub fn check_edge<R: Reach<N>, const N: usize>(
    reach: &R,
    obstacles: &Obstacles,
    initial: &SparsePolyZonotope,
    control: &R::Control,
    cover: &mut Vec<SparsePolyZonotope>,
) -> (SafetyVerdict, Option<SparsePolyZonotope>) {
    cover.clear();
    let end = reach.propagate(initial, control, cover);

    if end.is_none() || cover.is_empty() {
        return (SafetyVerdict::Indeterminate, end);
    }

    (obstacles.check_sets(cover), end)
}

/// [`check_edge`], then, for an edge the model enclosed but could not prove safe,
/// [`Reach::certify_collision`]: the verdict is [`SafetyVerdict::Unsafe`] if the model
/// proves a collision and the witness passes a sanity check, and
/// [`SafetyVerdict::Indeterminate`] otherwise.
///
/// `root` is the start set of the search and `path` gives the controls from it to
/// `initial`. `path` is called only when a collision proof is asked for, so a proven-safe
/// edge costs nothing extra. An edge the model could not enclose, and an empty cover,
/// stay `Indeterminate` without asking.
///
/// # Panics
///
/// Panics if the model's sets do not have the obstacles' dimension.
pub fn check_edge_certified<R: Reach<N>, const N: usize>(
    reach: &R,
    obstacles: &Obstacles,
    root: &SparsePolyZonotope,
    path: impl FnOnce() -> Vec<R::Control>,
    initial: &SparsePolyZonotope,
    control: &R::Control,
    cover: &mut Vec<SparsePolyZonotope>,
) -> (SafetyVerdict, Option<SparsePolyZonotope>) {
    let (verdict, end) = check_edge(reach, obstacles, initial, control, cover);
    if verdict.is_safe() || end.is_none() || cover.is_empty() {
        return (verdict, end);
    }

    let witness = reach
        .certify_collision(root, &path(), control, cover, obstacles)
        .filter(|w| is_plausible(w, obstacles, cover, N));

    (witness.map_or(verdict, SafetyVerdict::Unsafe), end)
}

/// Whether `witness` names an obstacle and its enclosure has `n` dimensions, lies, in
/// plain `f64`, inside that obstacle, and overlaps the interval hull of a `cover` set.
///
/// The path before the edge was proven safe, so a proven collision lies on the edge, and
/// its states lie in the edge's cover sets. A guard against hooks that return garbage, not
/// a proof: near a boundary it may reject a correctly certified collision, which only costs
/// the witness.
fn is_plausible(
    witness: &Witness,
    obstacles: &Obstacles,
    cover: &[SparsePolyZonotope],
    n: usize,
) -> bool {
    let Some(obstacle) = obstacles.polytopes().get(witness.obstacle) else {
        return false;
    };
    let enclosure = &witness.enclosure.0;
    let on_the_edge = cover.iter().any(|set| {
        set.interval_hull()
            .0
            .iter()
            .zip(enclosure)
            .all(|(h, x)| x.lo <= h.hi && h.lo <= x.hi)
    });

    enclosure.len() == n
        && on_the_edge
        && obstacle.facets.iter().all(|h| {
            h.normal.len() == n
                && h.normal
                    .iter()
                    .zip(enclosure)
                    .map(|(&a, x)| (a * x.lo).max(a * x.hi))
                    .sum::<f64>()
                    <= h.offset
        })
}
