//! Certified collisions: `Unsafe` carries a witness only when the model certifies one.

use core::cell::Cell;

use polyzonotope::{Interval, IntervalBox, Polytope, SparsePolyZonotope, Zonotope};
use robust_planning::{
    Obstacles, Reach, ReachChecker, SafetyVerdict, WithSteering, Witness, check_edge,
    check_edge_certified,
};
use sampling_planning::{Euclidean, StraightLine, Validity, ValidityChecker};

/// The box `[lo, hi]²` as a set.
fn square(lo: f64, hi: f64) -> SparsePolyZonotope {
    SparsePolyZonotope::from_zonotope(&Zonotope::from_box(&IntervalBox(vec![
        Interval::new(lo, hi);
        2
    ])))
}

/// The obstacle `[0, 3]²`, which contains every cover set of [`Overlap`].
fn obstacles() -> Obstacles {
    let far = Polytope::from_box(&IntervalBox(vec![Interval::new(20.0, 30.0); 2]));
    let near = Polytope::from_box(&IntervalBox(vec![Interval::new(0.0, 3.0); 2]));

    Obstacles::new(vec![far, near], 4)
}

/// A witness with the enclosure `[lo, hi]` in every one of `n` axes, at obstacle `obstacle`.
fn witness(lo: f64, hi: f64, n: usize, obstacle: usize) -> Witness {
    Witness {
        step: 3,
        obstacle,
        time: Interval::new(0.25, 0.5),
        enclosure: IntervalBox(vec![Interval::new(lo, hi); n]),
    }
}

/// A model whose every edge is covered by the box `[1, 2]²`, which lies inside an obstacle,
/// and whose collision hook returns `witness`.
struct Overlap {
    /// What [`Reach::certify_collision`] returns; `None` keeps the default behavior.
    witness: Option<Witness>,
}

impl Reach<2> for Overlap {
    /// The end point of the edge.
    type Control = [f64; 2];

    fn propagate(
        &self,
        initial: &SparsePolyZonotope,
        _: &[f64; 2],
        cover: &mut Vec<SparsePolyZonotope>,
    ) -> Option<SparsePolyZonotope> {
        cover.push(square(1.0, 2.0));

        Some(initial.clone())
    }

    fn certify_collision(
        &self,
        _: &SparsePolyZonotope,
        _: &[[f64; 2]],
        _: &[f64; 2],
        _: &[SparsePolyZonotope],
        _: &Obstacles,
    ) -> Option<Witness> {
        self.witness.clone()
    }
}

/// Checks one edge of `model` from the box `[1, 2]²`, which is also the root.
fn verdict(model: &impl Reach<2, Control = [f64; 2]>) -> SafetyVerdict {
    let start = square(1.0, 2.0);
    check_edge_certified(
        model,
        &obstacles(),
        &start,
        Vec::new,
        &start,
        &[1.5, 1.5],
        &mut Vec::new(),
    )
    .0
}

#[test]
fn overlap_without_a_witness_is_indeterminate() {
    /// [`Overlap`] without a collision hook, so it uses the default.
    struct NoHook;

    impl Reach<2> for NoHook {
        /// The end point of the edge.
        type Control = [f64; 2];

        fn propagate(
            &self,
            initial: &SparsePolyZonotope,
            _: &[f64; 2],
            cover: &mut Vec<SparsePolyZonotope>,
        ) -> Option<SparsePolyZonotope> {
            cover.push(square(1.0, 2.0));

            Some(initial.clone())
        }
    }

    assert_eq!(verdict(&NoHook), SafetyVerdict::Indeterminate);
    assert_eq!(
        verdict(&Overlap { witness: None }),
        SafetyVerdict::Indeterminate
    );
}

#[test]
fn certified_witness_makes_the_edge_unsafe() {
    let model = Overlap {
        witness: Some(witness(1.4, 1.6, 2, 1)),
    };

    assert_eq!(
        verdict(&model),
        SafetyVerdict::Unsafe(witness(1.4, 1.6, 2, 1))
    );
    assert_eq!(
        check_edge(
            &model,
            &obstacles(),
            &square(1.0, 2.0),
            &[1.5, 1.5],
            &mut Vec::new()
        )
        .0,
        SafetyVerdict::Indeterminate,
        "the planners' edge check never asks for a proof"
    );
}

#[test]
fn implausible_witness_is_dropped() {
    for bad in [
        witness(1.4, 1.6, 2, 0),
        witness(1.4, 1.6, 2, 7),
        witness(2.5, 3.5, 2, 1),
        witness(2.5, 2.9, 2, 1),
        witness(1.4, 1.6, 1, 1),
    ] {
        let model = Overlap {
            witness: Some(bad.clone()),
        };

        assert_eq!(
            verdict(&model),
            SafetyVerdict::Indeterminate,
            "{bad:?} is outside its obstacle or the edge's sets, names none, or has the wrong dimension"
        );
    }
}

#[test]
fn safe_edges_never_become_unsafe_nor_replay_their_path() {
    let model = Overlap {
        witness: Some(witness(1.4, 1.6, 2, 0)),
    };
    let clear = Obstacles::new(
        vec![Polytope::from_box(&IntervalBox(vec![
            Interval::new(
                5.0, 6.0
            );
            2
        ]))],
        4,
    );
    let asked = Cell::new(false);
    let start = square(1.0, 2.0);
    let (verdict, _) = check_edge_certified(
        &model,
        &clear,
        &start,
        || {
            asked.set(true);
            Vec::new()
        },
        &start,
        &[1.5, 1.5],
        &mut Vec::new(),
    );

    assert_eq!(verdict, SafetyVerdict::Safe);
    assert!(!asked.get(), "the path of a safe edge is never built");
}

#[test]
fn edges_the_model_cannot_enclose_are_indeterminate_without_a_witness() {
    /// Covers the start of every edge, then gives up before its end.
    struct Refuses;

    impl Reach<2> for Refuses {
        /// The end point of the edge.
        type Control = [f64; 2];

        fn propagate(
            &self,
            _: &SparsePolyZonotope,
            _: &[f64; 2],
            cover: &mut Vec<SparsePolyZonotope>,
        ) -> Option<SparsePolyZonotope> {
            cover.push(square(1.0, 2.0));

            None
        }

        /// Would certify a collision; never asked, because the edge was not enclosed.
        fn certify_collision(
            &self,
            _: &SparsePolyZonotope,
            _: &[[f64; 2]],
            _: &[f64; 2],
            _: &[SparsePolyZonotope],
            _: &Obstacles,
        ) -> Option<Witness> {
            Some(witness(1.4, 1.6, 2, 1))
        }
    }

    let clear = Obstacles::new(
        vec![Polytope::from_box(&IntervalBox(vec![
            Interval::new(
                5.0, 6.0
            );
            2
        ]))],
        4,
    );

    for obstacles in [clear, obstacles()] {
        let start = square(1.0, 2.0);
        let (verdict, end) = check_edge_certified(
            &Refuses,
            &obstacles,
            &start,
            Vec::new,
            &start,
            &[1.5, 1.5],
            &mut Vec::new(),
        );

        assert_eq!(verdict, SafetyVerdict::Indeterminate);
        assert_eq!(end, None);
    }
}

#[test]
fn checker_reports_a_certified_collision_as_invalid_through_with_steering() {
    let checker = |witness| {
        ReachChecker::new(
            obstacles(),
            WithSteering::new(Overlap { witness }, StraightLine::new(10.0)),
            [0.5, 0.5],
        )
    };
    let (from, to) = ([1.5, 1.5], [1.6, 1.5]);

    assert_eq!(
        checker(Some(witness(1.4, 1.6, 2, 1))).check_motion(&Euclidean::<2>, &from, &to),
        Validity::Invalid
    );
    assert_eq!(
        checker(None).check_motion(&Euclidean::<2>, &from, &to),
        Validity::Unknown
    );
}
