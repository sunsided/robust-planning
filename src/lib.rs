//! # Robust planning
//!
//! Planning over reachable sets under uncertainty: Robust-RRT and reachability-guided search.
//!
//! Every check in this crate is conservative. A check that cannot prove safety answers
//! [`SafetyVerdict::Indeterminate`], never [`SafetyVerdict::Safe`], and planners reject
//! anything that is not proven safe.
//!
//! ## Building blocks
//!
//! - [`Reach`]: propagates a reachable set along one edge under one control. Implement it for
//!   your dynamics, or enable the `reach` feature for the models in `models`, built on
//!   polyzonotope-reach.
//!   Its optional [`Reach::certify_collision`] hook lets a model prove that an unproven
//!   edge collides, by replaying the path from the root, which turns it into
//!   [`SafetyVerdict::Unsafe`] with a [`Witness`]. [`check_edge`] runs one edge check for
//!   planners, which accept only safe edges; [`check_edge_certified`] also asks for that
//!   proof.
//! - [`Steer`]: picks the control of one edge. Implement it on the model, or pair a model
//!   with a steering function through [`WithSteering`]; `sampling-planning`'s
//!   [`StraightLine`](sampling_planning::StraightLine) steers models whose control is a
//!   setpoint.
//! - [`Cost`]: how planners price an edge: the nominal length, or the length plus a weight
//!   times the width of the edge's end set (a robustness-weighted cost).
//! - [`Obstacles`]: polytope obstacles, checked against reachable sets with optional
//!   refinement by splitting.
//! - [`Goal`]: a goal region tested against whole reachable sets. [`PolytopeGoal`] is a
//!   convex polytope in H-representation; it answers
//!   [`Containment::Inside`](polyzonotope::Containment::Inside) only when the set is proven
//!   inside.
//! - [`proven_within`] and [`decide_within`]: prove one set inside a zonotope in up to four
//!   dimensions, through polyzonotope's set-in-polytope test on an inner
//!   H-representation with rigorously rounded facets.
//! - [`ReachChecker`]: a [`sampling_planning::ValidityChecker`] that runs a [`Reach`] model
//!   along each motion, so `sampling-planning`'s planners only accept proven-safe edges.
//! - [`RobustRrt`]: an RRT whose nodes carry the reachable set they are reached with.
//! - [`RobustRrtStar`]: the RRT* variant of [`RobustRrt`]. Choose-parent and rewiring accept
//!   only proven-safe edges, and a rewire re-propagates and re-proves the whole moved
//!   subtree before it commits.
//! - [`ReachSearch`]: A* over reachable-set nodes along a fixed set of motion primitives,
//!   expanding only proven-safe edges, with deduplication on a lattice of nominal states.
//!
//! ## The `sound` feature
//!
//! Without `sound`, polyzonotope computes in plain `f64`, so [`SafetyVerdict::Safe`] means
//! "safe up to floating-point rounding". Only with `sound` (outward rounding) is it a proof.
//! See `docs/design.md`.
//!
//! Repository: <https://github.com/sunsided/robust-planning>

#![forbid(unsafe_code)]

mod checker;
pub mod containment;
mod cost;
mod goal;
#[cfg(feature = "reach")]
pub mod models;
mod node;
mod obstacles;
mod reach;
pub mod robust_rrt;
pub mod robust_rrt_star;
pub mod search;
mod steer;
mod verdict;

pub use checker::ReachChecker;
pub use containment::{decide_within, proven_within};
pub use cost::Cost;
pub use goal::{Goal, PolytopeGoal};
pub use node::Node;
pub use obstacles::Obstacles;
pub use reach::{Reach, check_edge, check_edge_certified};
pub use robust_rrt::RobustRrt;
pub use robust_rrt_star::RobustRrtStar;
pub use search::ReachSearch;
pub use steer::{Steer, WithSteering};
pub use verdict::{SafetyVerdict, Witness};

pub use polyzonotope;
#[cfg(feature = "reach")]
pub use polyzonotope_reach;
pub use sampling_planning;
