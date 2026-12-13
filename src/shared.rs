/*!
Shared network analysis components.

This module contains the following elements:

- [`NetworkAnalysis`], a trait implemented for both
  [`MeshAnalysis`](crate::MeshAnalysis) and
  [`NodalAnalysis`](crate::NodalAnalysis) which specifies a common interface for
  both construction and solving as well as the corresponding [`SolveError`].
- [`SolverConfig`], a struct which configures the nonlinear solver, its
  convergence tolerances, and optional source stepping.
- [`EdgeValueInputs`], an enum defining either constant or variable resistances,
  edge current / voltage sources as well as three aliases [`Resistances`],
  [`CurrentSources`] and [`VoltageSources`].
*/

use crate::SourceStepping;
use crate::matrix::Matrix;
use crate::solver::IterationContext;
use crate::{MatrixView, MatrixViewMut};
use crate::{SolverAlgorithm, Type, network::Network};
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;
use std::ops::Index;
use std::sync::Arc;

/**
An error returned from a failed call to [`solve`](`NetworkAnalysis::solve`).
 */
#[derive(Debug, Clone)]
pub enum SolveError {
    /**
    The maximum number of iterations defined in [`SolverConfig`] has been
    reached without finding a solution. Consider either increasing the iteration
    maximum or relaxing the tolerances (see docstring of [`SolverConfig`]).
    */
    MaxIterReached(usize),
    /**
    The coefficient matrix or Jacobian cannot be solved, for example because
    the network lacks an independent equation. Check its topology and any
    custom Jacobian for linear dependence.
     */
    SingularJacobian,
    /**
    For one of resistance, current or voltage sources (see `slice_type`), the
    `Slice` variant has been used. The length of the underlying slice is not
    equal to the edge count.
     */
    SliceWrongLength {
        /// Slice type (resistance, current or voltage source).
        slice_type: Type,
        /// Length of the slice.
        slice_length: usize,
        /// Number of edges.
        edge_count: usize,
    },
    /**
    For one of resistance, current or voltage sources (see `idx_and_val_type`),
    the `IdxAndVals` variant has been used. At least one of the indices (`idx`)
    is equal to or larger than the edge count, which would result in an
    out-of-bounds access.
    */
    OutOfBoundsIdx {
        /// Edge type (resistance, current or voltage source).
        idx_and_val_type: Type,
        /// Index which is larger than edge_count.
        idx: usize,
        /// Number of edges.
        edge_count: usize,
    },
    /**
    [`Resistances`] must always have positive values (larger than zero), but the
    negative value `val` was found at edge `idx`.
     */
    NonPositiveResistance {
        /// Value of the non-positive resistance.
        val: f64,
        /// Index of the non-positive resistance.
        idx: usize,
    },
    /**
    If one of [`Resistances`], [`CurrentSources`] or [`VoltageSources`] produce
    a nonzero value `val` at edge `idx`, but the edge has a different type
    `edge_type_at_idx`, this error variant is returned. As explained in the
    docstrings of the two enums, they must only produce nonzero values for edges
    of the same type.
     */
    NonzeroForMismatchedEdgeType {
        /// Value of the mismatched edge.
        val: f64,
        /// Index of the mismatched edge.
        idx: usize,
        /// Edge type at `idx` (resistance, current or voltage source).
        edge_type_at_idx: Type,
        /// Type of the mismatched edge.
        edge_type_check: Type,
    },
    /// A custom Jacobian was supplied for an algorithm that does not use one.
    CustomJacobianUnsupported,
    /// Newton's backtracking could not find a sufficiently improving step.
    LineSearchFailed,
    /// A numerical solver setting is outside its supported range.
    InvalidSolverConfig,
    /// A network callback produced a non-finite value.
    NonFiniteEvaluation,
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolveError::MaxIterReached(count) => write!(
                                                f,
                                                "defined maximum number of iterations {count} reached without converging. Try to reduce the convergence
                criteria or to increase the maximum number of iterations (see `SolverConfig`)."
                                            ),
            SolveError::SingularJacobian => write!(f, "coefficient matrix or Jacobian could not be solved; check network topology and callbacks"),
            SolveError::SliceWrongLength { slice_type, slice_length, edge_count } => {
                        let slice_type_stringified = match slice_type {
                            Type::Voltage => "voltage excitation",
                            Type::Current => "current excitation",
                            Type::Resistance => "resistance",
                        };
                        write!(f, "given {slice_type_stringified} slice length {slice_length} does not match edge count {edge_count}.")
                    },
            SolveError::OutOfBoundsIdx { idx_and_val_type, idx, edge_count } => {
                        let idx_and_val_type_stringified = match idx_and_val_type {
                            Type::Voltage => "voltage excitation",
                            Type::Current => "current excitation",
                            Type::Resistance => "resistance",
                        };
                        write!(f, "index {idx} specified in the {idx_and_val_type_stringified} index - value pair slice is larger than the edge count {edge_count}.")
                    },
            SolveError::NonPositiveResistance{val, idx } => write!(
                                        f, "detected negative resistance value {val} at index {idx}."),
            SolveError::NonzeroForMismatchedEdgeType { val, idx, edge_type_at_idx, edge_type_check } => write!(
                                        f, "nonzero value {val} at index {idx} not allowed (expected edge type {edge_type_check}, found {edge_type_at_idx})."),
            SolveError::CustomJacobianUnsupported => write!(
                f,
                "a custom Jacobian is only supported by the Newton-Raphson algorithm"
            ),
            SolveError::LineSearchFailed => write!(f, "line search failed to reduce the residual"),
            SolveError::InvalidSolverConfig => write!(f, "invalid solver configuration"),
            SolveError::NonFiniteEvaluation => {
                write!(f, "network evaluation produced a non-finite value")
            }
        }
    }
}

impl std::error::Error for SolveError {}

/**
Solution created by successfull [`solve`](NetworkAnalysis::solve) call

This struct is created after an successfull call to solve and provides accessors
to the calculated edge resistance, edge voltage and edge current (as slices) as
well as the number of iterations. It borrows the edge information from internal
buffers of the analysis struct ([`MeshAnalysis`](crate::MeshAnalysis) or
[`NodalAnalysis`](crate::NodalAnalysis)), therefore it needs to be dropped
before the next call to [`solve`](NetworkAnalysis::solve). This is enforced by
the lifetime constraint. Consider copying the information from the slices
returned by the accessor methods if it needs to persist.
 */
pub struct Solution<'a> {
    buf: &'a Buffer,
    edge_types: &'a [Type],
    iter_count: usize,
}

impl<'a> Solution<'a> {
    pub(crate) fn new(buf: &'a Buffer, edge_types: &'a [Type], iter_count: usize) -> Self {
        Self {
            buf,
            edge_types,
            iter_count,
        }
    }

    /**
    Returns a filtered view on [`Solution::resistances`], which shows only those
    entries of the edge resistance slice where the corresponding edge is a
    resistance.
     */
    pub fn resistances_and_indices(&'a self) -> EdgeValueAndType<'a> {
        EdgeValueAndType {
            values: self.buf.edge_resistances.as_slice(),
            edge_types: self.edge_types,
            value_type: Type::Resistance,
        }
    }

    /**
    Returns all edge resistances of the network. If an edge is not a resistance,
    the corresponding entry in the slice is zero.
     */
    pub fn resistances(&self) -> &[f64] {
        self.buf.edge_resistances.as_slice()
    }

    /**
    Returns all edge currents of the network.
     */
    pub fn currents(&self) -> &[f64] {
        self.buf.edge_currents.as_slice()
    }

    /**
    Returns all edge voltages of the network.
     */
    pub fn voltages(&self) -> &[f64] {
        // Add the voltage excitations
        self.buf.edge_voltages.as_slice()
    }

    /**
    Returns the edge types of the network.
     */
    pub fn edge_types(&self) -> &[Type] {
        // Add the voltage excitations
        self.edge_types
    }

    /**
    Returns the number of nonlinear corrections in the successful solve.

    When source stepping is used, this is the sum across successful
    continuation stages. Failed attempts are excluded. A directly solved
    constant network returns zero.
     */
    pub fn iter_count(&self) -> usize {
        self.iter_count
    }
}

/**
This struct contains the edge `values` (resistance, current or voltage)
specified by its field `value_type`. It is usually created from the
[`Solution::resistances_and_indices`] method, but can also be constructuted
manually if needed.

The struct methods provide iterators ([`EdgeValueAndType::iter`] and the
parallelized variant [`EdgeValueAndType::par_iter`]) which return only those
entries of `values` where the edge type corresponds to `value_type` as well as
the corresponding edge index. See [`EdgeValueAndType::iter`] for an example.
 */
#[derive(Debug)]
pub struct EdgeValueAndType<'a> {
    /// Edge values.
    pub values: &'a [f64],
    /// Edge types.
    pub edge_types: &'a [Type],
    /// Type of this struct (resistance, current or voltage source).
    pub value_type: Type,
}

impl<'a> EdgeValueAndType<'a> {
    /**
    Returns an iterator over the value (resistance, current or voltage) and the
    corresponding edge index. This index is always within bounds of `values` and
    `edge_types`.

    # Examples

    The following entries are the solutions of a network, where the second edge
    is a voltage source, all other edges are resistances. The iterator makes
    sure only "real" resistance values (belonging to actual resistances) are
    returned.
    ```
    use network_analysis::{Type, EdgeValueAndType};

    let values = &[1.0, 0.0, 3.0, 4.0];
    let edge_types = &[Type::Resistance, Type::Voltage, Type::Resistance, Type::Resistance];
    let edge_value_and_type = EdgeValueAndType {
        values,
        edge_types,
        value_type: Type::Resistance // Filter for resistances
    };

    let mut iter = edge_value_and_type.iter();
    assert_eq!(iter.next(), Some((0, 1.0)));
    assert_eq!(iter.next(), Some((2, 3.0)));
    assert_eq!(iter.next(), Some((3, 4.0)));
    assert_eq!(iter.next(), None);
    ```
     */
    pub fn iter(&self) -> impl Iterator<Item = (usize, f64)> {
        self.values
            .iter()
            .cloned()
            .zip(self.edge_types.iter().cloned())
            .enumerate()
            .filter_map(|(idx, (val, edge))| {
                if edge == self.value_type {
                    Some((idx, val))
                } else {
                    None
                }
            })
    }

    /**
    Parallelized (threaded) variant of [`EdgeValueAndType::iter`] (based on
    [`rayon`]).
     */
    pub fn par_iter(&self) -> impl ParallelIterator<Item = (usize, f64)> {
        self.values
            .par_iter()
            .cloned()
            .zip(self.edge_types.par_iter().cloned())
            .enumerate()
            .filter_map(|(idx, (val, edge))| {
                if edge == Type::Resistance {
                    Some((idx, val))
                } else {
                    None
                }
            })
    }
}

/**
A variant of [`EdgeValueAndType`] which returns mutable references to the
value(s).

This struct is provided as an argument for [`EdgeValueInputs::Function`] or
[`EdgeValueInputs::Function`] by [`NetworkAnalysis::solve`] to give a filtered
view on the current / voltage sources (via its iterators
[`EdgeValueAndTypeMut::iter_mut`] and the parallelized variant
[`EdgeValueAndTypeMut::par_iter_mut`]). This makes it easier to avoid populating
the underlying slices with wrong entries (e.g. writing a resistance value to a
current source edge). The underlying slice is still available in the `values`
field. See [`EdgeValueAndTypeMut::iter_mut`] for an example.
 */
#[derive(Debug)]
pub struct EdgeValueAndTypeMut<'a> {
    /// Edge values.
    pub values: &'a mut [f64],
    /// Edge types.
    pub edge_types: &'a [Type],
    /// Type of this struct (resistance, current or voltage source).
    pub value_type: Type,
}

impl<'a> EdgeValueAndTypeMut<'a> {
    /**
    Returns an iterator over a mutable reference of the value (resistance,
    current or voltage) and the corresponding edge index. This index is always
    within bounds of `values` and `edge_types`.

    # Examples

    All resistances of a network are dependent on the current going through them
    (formula `r = 1 + current^2`). Using [`EdgeValueAndTypeMut`], this can be
    realized in a very simple way.
    ```
    use network_analysis::{Type, EdgeValueAndTypeMut, FunctionArgs};

    fn resistance_calc(mut input: FunctionArgs<'_>) {
        for (idx, resistance) in input.edge_value_and_type.iter_mut() {
            // SAFETY: When using `FunctionArgs`, the indices returned by the iterator are guaranteed to be in bounds of the edge slices.
            let edge_current = unsafe{input.edge_currents.get_unchecked(idx)};
            *resistance = 1.0 + edge_current.powi(2);
        }
    }

    let resistances = &mut [0.0, 0.0, 0.0, 0.0];
    let edge_types = &[Type::Resistance, Type::Voltage, Type::Resistance, Type::Resistance];
    let edge_value_and_type = EdgeValueAndTypeMut {
        values: resistances,
        edge_types,
        value_type: Type::Resistance // Filter for resistances
    };

    // This struct is provided `NetworkAnalysis::solve` when using it for analyzing a network
    let input = FunctionArgs {
        edge_value_and_type,
        edge_currents: &[1.0, 2.0, 3.0, 4.0], // Arbitrary numbers
        edge_voltages: &[1.0, 2.0, 3.0, 4.0], // Arbitrary numbers
    };

    resistance_calc(input);

    // Check the populated values
    assert_eq!(resistances[0], 2.0);
    assert_eq!(resistances[1], 0.0); // Filtered out
    assert_eq!(resistances[2], 10.0);
    assert_eq!(resistances[3], 17.0);
    ```
     */
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (usize, &'_ mut f64)> {
        self.values
            .iter_mut()
            .zip(self.edge_types.iter().cloned())
            .enumerate()
            .filter_map(|(idx, (val, edge))| {
                if edge == self.value_type {
                    Some((idx, val))
                } else {
                    None
                }
            })
    }

    /**
    Parallelized (threaded) variant of [`EdgeValueAndTypeMut::iter_mut`] (based
    on [`rayon`]).
     */
    pub fn par_iter_mut(&mut self) -> impl ParallelIterator<Item = (usize, &'_ mut f64)> {
        self.values
            .par_iter_mut()
            .zip(self.edge_types.par_iter().cloned())
            .enumerate()
            .filter_map(|(idx, (val, edge))| {
                if edge == Type::Resistance {
                    Some((idx, val))
                } else {
                    None
                }
            })
    }
}

/**
A simple container for the values provided to [`EdgeValueInputs::Function`] or
[`EdgeValueInputs::Function`] by the [`NetworkAnalysis::solve`] method. See
[`EdgeValueAndTypeMut::iter_mut`] for an example on how to use it.
 */
pub struct FunctionArgs<'a> {
    /// See [`EdgeValueAndTypeMut`].
    pub edge_value_and_type: EdgeValueAndTypeMut<'a>,
    /// Edge currents calculated for the current iteration.
    pub edge_currents: &'a [f64],
    /// Edge voltages calculated for the current iteration.
    pub edge_voltages: &'a [f64],
}

/**
Trait which defines functionality shared between
[`MeshAnalysis`](crate::MeshAnalysis) and
[`NodalAnalysis`](crate::NodalAnalysis).
 */
pub trait NetworkAnalysis: Sized {
    /// The analysis formulation implemented by this type.
    const METHOD: AnalysisMethod;

    /**
    Creates a new [`MeshAnalysis`](crate::MeshAnalysis) or
    [`NodalAnalysis`](crate::NodalAnalysis) instance from the given network.
    Since the network has already been checked during its creation, this
    operation is infallible.
     */
    fn new(network: &Network) -> Self;

    /**
    Tries to solve the network for the given excitations and resistances.

    This is the central method of [`NetworkAnalysis`] which tries to calculate a
    [`Solution`] which satisfies the given constraints (excitations and
    resistance). Depending on the chosen method
    ([`MeshAnalysis`](crate::MeshAnalysis) or
    [`NodalAnalysis`](crate::NodalAnalysis)), the problem is transformed into a
    matrix equation of the type `A * x = b` using the
    [mesh](https://en.wikipedia.org/wiki/Mesh_analysis) or
    [nodal](https://en.wikipedia.org/wiki/Nodal_analysis) methods. Such a system
    can be solved directly if `A` and `b` (resistances and excitations) are
    constant. Otherwise, the solver uses the algorithm selected by
    [`SolverConfig::algorithm`]. The default is Newton–Raphson with backtracking
    and source stepping on failure. See [`SolverAlgorithm`] for alternatives.

    This method expects the following mandatory information:

    - `resistances`: EdgeValueInputs of the network, see [`Resistances`].
    - `current_src`: Current excitation of the network, see [`CurrentSources`].
    - `voltage_src`: Voltage excitation of the network, see [`VoltageSources`].

    Optional initial values and a custom Jacobian are configured with the
    [`SolveBuilder`] methods [`with_initial_values`](SolveBuilder::with_initial_values)
    and [`with_custom_jacobian`](SolveBuilder::with_custom_jacobian). The
    builder borrows this analysis mutably until solving is complete.

    Callback functions may be called repeatedly at trial states, including
    states later rejected by line search or source stepping. They should
    calculate outputs solely from the supplied arguments; a history-dependent
    material law needs its own explicit state model rather than relying on
    callback invocation order.

    - `initial_edge_resistances`: For function-based resistances, these values
      initialize the first linearized system. Otherwise the resistance callback
      is evaluated using the initial edge currents. Constant resistances are
      always taken from `resistances`.
    - `initial_edge_currents`: Initial values passed to resistance and
      excitation callbacks before the first linearized solve. Defaults to zero
      for every edge. These are guesses, not prescribed currents.
    - `jacobian`: Optional callback receiving a mutable Jacobian view and
      immutable [`State`]. Only Newton–Raphson uses a Jacobian; supplying one
      with Picard or Anderson returns an error. See [`State`] for an example.

    The solver also requires its numerical configuration:

    - `config`: See [`SolverConfig`]. This struct provides reasonable defaults
      via its [`Default`] implementation.

    The ordinary call uses default initial values and, with the default
    algorithm, a finite-difference Jacobian:

    ```
    # use network_analysis::*;
    # fn example(
    #     analysis: &mut MeshAnalysis,
    #     resistances: Resistances<'_>,
    #     currents: CurrentSources<'_>,
    #     voltages: VoltageSources<'_>,
    #     config: &SolverConfig,
    # ) -> Result<(), SolveError> {
    analysis.solve(resistances, currents, voltages, config)?;
    # Ok(())
    # }
    ```

    To provide initial values and a custom Jacobian, configure them
    independently in the fluent builder chain:

    ```ignore
    analysis
        .with_initial_values(&initial_edge_resistances, &initial_edge_currents)
        .with_custom_jacobian(&mut jacobian)
        .solve(resistances, currents, voltages, &config)?;
    ```

    # Examples

    The following example shows how to solve a network with both current and
    voltage source and a resistance value which depends on the current going
    through it.

    ```
    use std::collections::HashMap;
    use approxim; // Needed for result assertion
    use network_analysis::*;

    // Problem definition
    // =====================================================================

    /*
    This creates the following network with a current source at 0 and a voltage source at 3
     ┌─[1]─┬─[2]─┐
    [0]   [6]   [3]
     └─[5]─┴─[4]─┘
     */
    let mut edges: Vec<EdgeListEdge> = Vec::new();
    edges.push(EdgeListEdge::new(vec![5], vec![1], Type::Current));
    edges.push(EdgeListEdge::new(vec![0], vec![2, 6], Type::Resistance));
    edges.push(EdgeListEdge::new(vec![1, 6], vec![3], Type::Resistance));
    edges.push(EdgeListEdge::new(vec![2], vec![4], Type::Voltage));
    edges.push(EdgeListEdge::new(vec![3], vec![5, 6], Type::Resistance));
    edges.push(EdgeListEdge::new(vec![4, 6], vec![0], Type::Resistance));
    edges.push(EdgeListEdge::new(vec![1, 2], vec![4, 5], Type::Resistance));
    let network = Network::from_edge_list_edges(&edges).expect("valid network");

    /*
    Resistance 6 is the square root of the current going through it plus an
    offset of 1. All other resistances are 1.
     */
    let resistances = Resistances::Function(&|mut args: FunctionArgs<'_>| {
        for (idx, val) in args.edge_value_and_type.iter_mut() {
            if idx == 6 {
                *val = 1.0 + args.edge_currents[6].abs().sqrt();
            } else {
                *val = 1.0;
            }
        }
    });

    let voltages = VoltageSources::Slice(&[0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0]);
    let currents = CurrentSources::Slice(&[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let config = SolverConfig::default();

    // Solving and analyzing the solution
    // =====================================================================

    let mut mesh_analysis = MeshAnalysis::new(&network);
     let solution_mesh = mesh_analysis
         .solve(resistances, currents, voltages, &config)
         .expect("can be solved");

    // How many iterations were needed?
    assert!(solution_mesh.iter_count() < config.maxiter);

    let mut nodal_analysis = NodalAnalysis::new(&network);
     let solution_nodal = nodal_analysis
         .solve(resistances, currents, voltages, &config)
         .expect("can be solved");

    // How many iterations were needed?
    assert!(solution_nodal.iter_count() < config.maxiter);

    for solution in [solution_mesh, solution_nodal].into_iter() {
        // Check the resistances
        let r: HashMap<_, _> = solution.resistances_and_indices().iter().collect();
        assert_eq!(r[&1], 1.0);
        approxim::assert_abs_diff_eq!(r[&6], 1.532, epsilon = 1e-3);

        // Edge currents of 0, 1 and 5 are forced to be equal to the value of the current excitation
        assert_eq!(solution.currents()[0], 2.0);
        assert_eq!(solution.currents()[1], 2.0);
        assert_eq!(solution.currents()[5], 2.0);

        // Edge currents of 2, 3 and 4 are identical because of Kirchhoffs's law
        approxim::assert_abs_diff_eq!(solution.currents()[2], 2.283, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(solution.currents()[3], 2.283, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(solution.currents()[4], 2.283, epsilon = 1e-3);

        // Kirchhoff's current law is fulfilled: Current through edge 6 is the difference
        // between the current through the edges 0, 1 and 5 and the current through the
        // edges 2, 3 and 4
        approxim::assert_abs_diff_eq!(solution.currents()[6], -0.283, epsilon = 1e-3);
    }
    ```
    */
    fn solve<'a>(
        &'a mut self,
        resistances: Resistances,
        current_src: CurrentSources,
        voltage_src: VoltageSources,
        config: &SolverConfig,
    ) -> Result<Solution<'a>, SolveError> {
        self.solve_with_inits_and_jac(
            resistances,
            current_src,
            voltage_src,
            None,
            None,
            None,
            config,
        )
    }

    /**
    Starts a solve configured with initial edge values.

    Returns a [`SolveBuilder`] that also accepts a custom Jacobian before
    [`solve`](SolveBuilder::solve) is called. Both slices must contain one value
    per edge; see [`NetworkAnalysis::solve`] for their interpretation and the
    defaults used when they are omitted.
     */
    fn with_initial_values<'a>(
        &'a mut self,
        initial_edge_resistances: &'a [f64],
        initial_edge_currents: &'a [f64],
    ) -> SolveBuilder<'a, Self> {
        SolveBuilder {
            analysis: self,
            initial_edge_resistances: Some(initial_edge_resistances),
            initial_edge_currents: Some(initial_edge_currents),
            jacobian: None,
        }
    }

    /**
    Starts a solve configured with a custom Jacobian.

    Returns a [`SolveBuilder`] that also accepts initial edge values before
    [`solve`](SolveBuilder::solve) is called. See [`State`] for the callback
    contract and [`NetworkAnalysis::solve`] for the remaining inputs.

    This method only has an effect if the selected [`SolverAlgorithm`] of the
    [`SolverConfig`] uses an Jacobian (like [`SolverAlgorithm::NewtonRaphson`]).
     */
    fn with_custom_jacobian<'a>(
        &'a mut self,
        jacobian: &'a mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'a),
    ) -> SolveBuilder<'a, Self> {
        SolveBuilder {
            analysis: self,
            initial_edge_resistances: None,
            initial_edge_currents: None,
            jacobian: Some(jacobian),
        }
    }

    /**
    Implementation detail used by [`NetworkAnalysis::solve`] and
    [`SolveBuilder`].

    This method bypasses the builder and passes the optional initial values and
    the Jacobian callback directly. It is not intended to be called manually;
    prefer [`NetworkAnalysis::solve`] or the builder entry points
    [`NetworkAnalysis::with_initial_values`] and
    [`NetworkAnalysis::with_custom_jacobian`].
     */
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn solve_with_inits_and_jac<'a>(
        &'a mut self,
        resistances: Resistances,
        current_src: CurrentSources,
        voltage_src: VoltageSources,
        initial_edge_resistances: Option<&[f64]>,
        initial_edge_currents: Option<&[f64]>,
        jacobian: Option<&mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'a)>,
        config: &SolverConfig,
    ) -> Result<Solution<'a>, SolveError>;

    /**
    Returns the edge types.
     */
    fn edge_types(&self) -> &[Type];
}

/**
Builder for optional inputs to a network solve.

A `SolveBuilder` is created by [`NetworkAnalysis::with_initial_values`] or
[`NetworkAnalysis::with_custom_jacobian`]. It borrows the analysis and the
configured inputs until [`solve`](SolveBuilder::solve) consumes it. Both
optional inputs can be configured independently, which keeps the common call to
[`NetworkAnalysis::solve`] free of positional `None` arguments. The builder
introduces neither allocation nor persistent solver state.

# Examples

```
# use network_analysis::*;
# fn example<'a>(
#     analysis: &'a mut MeshAnalysis,
#     initial_resistances: &'a [f64],
#     initial_currents: &'a [f64],
#     resistances: Resistances<'_>,
#     currents: CurrentSources<'_>,
#     voltages: VoltageSources<'_>,
#     config: &SolverConfig,
# ) -> Result<(), SolveError> {
let solution = analysis
    .with_initial_values(initial_resistances, initial_currents)
    .solve(resistances, currents, voltages, config)?;
# let _ = solution;
# Ok(())
# }
```

See [`NetworkAnalysis::solve`] for the meaning of the mandatory inputs and the
defaults used when optional inputs are omitted.
 */
pub struct SolveBuilder<'a, N: NetworkAnalysis> {
    analysis: &'a mut N,
    initial_edge_resistances: Option<&'a [f64]>,
    initial_edge_currents: Option<&'a [f64]>,
    #[allow(clippy::type_complexity)]
    jacobian: Option<&'a mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'a)>,
}

impl<'a, N: NetworkAnalysis> SolveBuilder<'a, N> {
    /**
    Configures initial edge values for an iterative solve.

    `initial_edge_resistances` and `initial_edge_currents` must each contain one
    value per edge. See [`NetworkAnalysis::solve`] for how the values are used
    and which defaults apply when they are not configured.

    # Examples

    ```
    # use network_analysis::*;
    # fn example<'a>(
    #     analysis: &'a mut NodalAnalysis,
    #     initial_resistances: &'a [f64],
    #     initial_currents: &'a [f64],
    #     resistances: Resistances<'_>,
    #     currents: CurrentSources<'_>,
    #     voltages: VoltageSources<'_>,
    #     config: &SolverConfig,
    # ) -> Result<(), SolveError> {
    analysis
        .with_initial_values(initial_resistances, initial_currents)
        .solve(resistances, currents, voltages, config)?;
    # Ok(())
    # }
    ```
     */
    pub fn with_initial_values(
        mut self,
        initial_edge_resistances: &'a [f64],
        initial_edge_currents: &'a [f64],
    ) -> Self {
        self.initial_edge_resistances = Some(initial_edge_resistances);
        self.initial_edge_currents = Some(initial_edge_currents);
        self
    }

    /**
    Configures a custom Jacobian callback.

    The callback receives a mutable view of the Jacobian matrix and an immutable
    [`State`]. It must overwrite every entry it relies on; see [`State`] for the
    output-buffer contract and an example callback.

    This method only has an effect if the selected [`SolverAlgorithm`] of the
    [`SolverConfig`] uses an Jacobian (like [`SolverAlgorithm::NewtonRaphson`]).

    # Examples

    ```ignore
    analysis
        .with_custom_jacobian(&mut jacobian)
        .solve(resistances, currents, voltages, &config)?;
    ```

    See [`NetworkAnalysis::solve`] for the remaining solve inputs.
     */
    pub fn with_custom_jacobian(
        mut self,
        jacobian: &'a mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'a),
    ) -> Self {
        self.jacobian = Some(jacobian);
        self
    }

    /**
    Solves the network with the optional inputs collected by this builder.

    This is the terminal builder method. It forwards to
    [`NetworkAnalysis::solve`], so the mandatory arguments keep the same meaning
    there.

    # Examples

    ```ignore
    let solution = analysis
        .with_initial_values(&initial_resistances, &initial_currents)
        .with_custom_jacobian(&mut jacobian)
        .solve(resistances, currents, voltages, &config)?;
    ```
     */
    pub fn solve(
        self,
        resistances: Resistances,
        current_src: CurrentSources,
        voltage_src: VoltageSources,
        config: &SolverConfig,
    ) -> Result<Solution<'a>, SolveError> {
        self.analysis.solve_with_inits_and_jac(
            resistances,
            current_src,
            voltage_src,
            self.initial_edge_resistances,
            self.initial_edge_currents,
            self.jacobian,
            config,
        )
    }
}

/**
This trait provides the actual implementation of [`NetworkAnalysis::solve`].

The implementation relies on various private structs (to which the trait needs
to provide accessors). To avoid making all these structs public and to minimize
the interface of [`NetworkAnalysis`], this approach was chosen.
 */
pub(crate) trait NetworkAnalysisPriv: Sized {
    /// Formulation represented by this implementation.
    fn method(&self) -> AnalysisMethod;

    /**
    Calculates the edge currents and voltages from the network solution.
    */
    fn calculate_edge_currents_and_voltages(&mut self, threshold: usize);

    /// Refresh edge voltages after changing current-dependent resistances.
    fn refresh_after_resistances(&mut self, _threshold: usize) {}

    /// Number of leading system equations expressed in amperes.
    fn current_equation_count(&self) -> usize;

    /**
    Provides access to internals of the [`MeshAnalysis`] and [`NodalAnalysis`].
     */
    fn split_mut(
        &mut self,
    ) -> (
        &mut NetworkExcitation,
        &mut CoefficientMatrix,
        &Matrix<f64>,
        &Matrix<f64>,
        &ResistanceCoupling,
        &[Type],
        &mut Buffer,
    );

    /// Mutable access to the working buffers.
    fn buffer_mut(&mut self) -> &mut Buffer {
        self.split_mut().6
    }

    /// Copy the current coefficient matrix into the Jacobian workspace.
    fn copy_coefficient_matrix_to_jacobian(&mut self) {
        let (_, coefficient_matrix, _, _, _, _, buf) = self.split_mut();
        buf.jac
            .as_mut_slice()
            .copy_from_slice(coefficient_matrix.coefficient_matrix().as_slice());
    }

    /// Build the [`State`] snapshot and invoke a custom Jacobian callback.
    fn invoke_custom_jacobian(
        &mut self,
        jacobian: &mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + '_),
    ) {
        let method = self.method();
        let (
            network_excitation,
            coefficient_matrix,
            edge_to_system,
            unknowns_to_edges,
            resistance_coupling,
            edge_types,
            buf,
        ) = self.split_mut();
        let coefficient_matrix = coefficient_matrix.coefficient_matrix();
        let jacobian_rows = buf.jac.nrows();
        let jacobian_columns = buf.jac.ncols();
        jacobian(
            MatrixViewMut::new(buf.jac.as_mut_slice(), jacobian_rows, jacobian_columns),
            State {
                method,
                coefficient_matrix: coefficient_matrix.as_slice(),
                coefficient_matrix_shape: (coefficient_matrix.nrows(), coefficient_matrix.ncols()),
                unknowns: buf.x.as_slice(),
                excitation: network_excitation.network(),
                edge_to_system: edge_to_system.as_slice(),
                edge_to_system_shape: (edge_to_system.nrows(), edge_to_system.ncols()),
                unknowns_to_edges: unknowns_to_edges.as_slice(),
                unknowns_to_edges_shape: (unknowns_to_edges.nrows(), unknowns_to_edges.ncols()),
                resistance_coupling,
                edge_types,
                edge_resistances: buf.edge_resistances.as_slice(),
                edge_resistances_prev: buf.edge_resistances_prev.as_slice(),
                edge_currents: buf.edge_currents.as_slice(),
                edge_currents_prev: buf.edge_currents_prev.as_slice(),
                edge_voltages: buf.edge_voltages.as_slice(),
                edge_voltages_prev: buf.edge_voltages_prev.as_slice(),
            },
        );
    }

    fn prepare_coefficient_values(edge_types: &[Type], resistances: &[f64], output: &mut [f64]);

    fn validate_resistances(edge_types: &[Type], resistances: &[f64]) -> Result<(), SolveError> {
        for (index, (kind, &value)) in edge_types.iter().zip(resistances).enumerate() {
            if *kind == Type::Resistance {
                if !value.is_finite() {
                    return Err(SolveError::NonFiniteEvaluation);
                }
                if value <= 0.0 {
                    return Err(SolveError::NonPositiveResistance {
                        val: value,
                        idx: index,
                    });
                }
            }
        }
        Ok(())
    }

    /// Evaluate the full nonlinear system at the current unknown vector.
    fn evaluate(
        &mut self,
        resistances: &Resistances,
        current_src: &CurrentSources,
        voltage_src: &VoltageSources,
        config: &SolverConfig,
    ) -> Result<(), SolveError> {
        self.calculate_edge_currents_and_voltages(config.parallelism.matrix_vector_product);
        {
            let (_, coefficients, _, _, _, edge_types, buf) = self.split_mut();
            if !resistances.is_const() {
                resistances.calculate(FunctionArgs {
                    edge_value_and_type: EdgeValueAndTypeMut {
                        values: &mut buf.edge_resistances,
                        edge_types,
                        value_type: Type::Resistance,
                    },
                    edge_voltages: &buf.edge_voltages,
                    edge_currents: &buf.edge_currents,
                });
                Self::validate_resistances(edge_types, &buf.edge_resistances)?;
                Self::prepare_coefficient_values(
                    edge_types,
                    &buf.edge_resistances,
                    &mut buf.coefficient_values,
                );
                coefficients.calculate(&buf.coefficient_values, config.parallelism);
            }
        }
        self.refresh_after_resistances(config.parallelism.matrix_vector_product);
        let (excitation, coefficients, _, _, _, edge_types, buf) = self.split_mut();
        excitation.calculate(
            &buf.edge_currents,
            &buf.edge_voltages,
            current_src,
            voltage_src,
            edge_types,
            config.parallelism.matrix_vector_product,
        );
        if !excitation.network().iter().all(|value| value.is_finite()) {
            return Err(SolveError::NonFiniteEvaluation);
        }
        crate::linalg::gemv(
            &mut buf.f_x,
            coefficients.coefficient_matrix(),
            &buf.x,
            config.parallelism.matrix_vector_product,
        );
        for (residual, value) in buf.f_x.iter_mut().zip(excitation.network()) {
            *residual -= value;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn solve<'a>(
        &'a mut self,
        resistances: Resistances,
        current_src: CurrentSources,
        voltage_src: VoltageSources,
        initial_edge_resistances: Option<&[f64]>,
        initial_edge_currents: Option<&[f64]>,
        mut jacobian: Option<&mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'a)>,
        config: &SolverConfig,
    ) -> Result<Solution<'a>, SolveError> {
        config.validate()?;
        let first = if matches!(config.source_stepping, SourceStepping::Always(_)) {
            Err(SolveError::MaxIterReached(config.maxiter))
        } else {
            self.solve_stage(
                resistances,
                current_src,
                voltage_src,
                initial_edge_resistances,
                initial_edge_currents,
                None,
                jacobian.as_deref_mut(),
                1.0,
                config,
            )
        };
        let iterations = match (&config.source_stepping, first) {
            (_, Ok(count)) => count,
            (
                SourceStepping::OnFailure(stepping) | SourceStepping::Always(stepping),
                Err(
                    SolveError::MaxIterReached(_)
                    | SolveError::SingularJacobian
                    | SolveError::LineSearchFailed,
                ),
            ) => {
                let mut scale = 0.0;
                let mut step = stepping.initial_step;
                let mut retries = 0;
                let mut accepted_currents = initial_edge_currents.map(<[f64]>::to_vec);
                let mut accepted_resistances = initial_edge_resistances.map(<[f64]>::to_vec);
                let mut accepted_unknowns: Option<Vec<f64>> = None;
                let mut total = 0;
                loop {
                    let target = (scale + step).min(1.0);
                    match self.solve_stage(
                        resistances,
                        current_src,
                        voltage_src,
                        accepted_resistances.as_deref(),
                        accepted_currents.as_deref(),
                        accepted_unknowns.as_deref(),
                        jacobian.as_deref_mut(),
                        target,
                        config,
                    ) {
                        Ok(count) => {
                            total += count;
                            if target >= 1.0 {
                                break total;
                            }
                            let (_, _, _, _, _, _, buf) = self.split_mut();
                            accepted_currents = Some(buf.edge_currents.clone());
                            accepted_resistances = Some(buf.edge_resistances.clone());
                            accepted_unknowns = Some(buf.x.clone());
                            scale = target;
                            retries = 0;
                            step = (step * stepping.growth_factor).min(1.0 - scale);
                        }
                        Err(error) => {
                            if !matches!(
                                error,
                                SolveError::MaxIterReached(_)
                                    | SolveError::SingularJacobian
                                    | SolveError::LineSearchFailed
                            ) {
                                return Err(error);
                            }
                            retries += 1;
                            step *= stepping.reduction_factor;
                            if retries > stepping.max_retries || step < stepping.minimum_step {
                                if jacobian.is_none()
                                    && let Some(algorithm) = config.algorithm.fallback_algorithm()
                                {
                                    // A non-smooth characteristic can defeat
                                    // numerical Newton despite continuation.
                                    // Picard provides a derivative-free last
                                    // attempt at full excitation.
                                    let mut fallback = config.clone();
                                    fallback.algorithm = algorithm;
                                    break self.solve_stage(
                                        resistances,
                                        current_src,
                                        voltage_src,
                                        initial_edge_resistances,
                                        initial_edge_currents,
                                        None,
                                        None,
                                        1.0,
                                        &fallback,
                                    )?;
                                }
                                return Err(error);
                            }
                        }
                    }
                }
            }
            (_, Err(error)) => return Err(error),
        };
        let (_, _, _, _, _, edge_types, buf) = self.split_mut();
        Ok(Solution::new(buf, edge_types, iterations))
    }

    /// Prepare one solution stage at the requested source scale.
    #[allow(clippy::too_many_arguments)]
    fn initialize_stage(
        &mut self,
        resistances: &Resistances,
        current_src: &CurrentSources,
        voltage_src: &VoltageSources,
        initial_edge_resistances: Option<&[f64]>,
        initial_edge_currents: Option<&[f64]>,
        initial_unknowns: Option<&[f64]>,
        source_scale: f64,
        config: &SolverConfig,
    ) -> Result<(), SolveError> {
        // Limit scope of split_mut borrows.
        {
            let (network_excitation, _, _, _, _, edge_types, buf) = self.split_mut();

            // Check the input
            current_src.check(edge_types)?;
            voltage_src.check(edge_types)?;
            resistances.check(edge_types)?;

            // Reset the cached excitation and unknown buffers
            buf.x.iter_mut().for_each(|val| *val = 0.0);
            buf.edge_voltages.fill(0.0);
            network_excitation.init_solve(
                current_src,
                voltage_src,
                edge_types,
                source_scale,
                config.parallelism.matrix_vector_product,
            );

            // Initialize the edge currents
            if let Some(slice) = initial_edge_currents {
                if slice.len() != edge_types.len() {
                    return Err(SolveError::SliceWrongLength {
                        slice_length: slice.len(),
                        edge_count: edge_types.len(),
                        slice_type: Type::Current,
                    });
                }
                buf.edge_currents.as_mut_slice().copy_from_slice(slice);
            } else {
                buf.edge_currents
                    .as_mut_slice()
                    .iter_mut()
                    .for_each(|val| *val = 0.0);
            }
        }

        // Limit scope of split_mut borrows.
        {
            let (network_excitation, coefficient_matrix, _, _, _, edge_types, buf) =
                self.split_mut();

            // The following procedure is structured according to figure 5.12 in:
            // Mathis, S.: Permanentmagneterregte Line-Start-Antriebe in Ferrittechnik,
            // PhD thesis, TU Kaiserslautern, Shaker-Verlag, 2019
            // "Anlaufrechnung"
            // Block 1: Initial coefficient matrix and excitation vector
            if let Some(slice) = initial_edge_resistances
                && slice.len() != edge_types.len()
            {
                return Err(SolveError::SliceWrongLength {
                    slice_length: slice.len(),
                    edge_count: edge_types.len(),
                    slice_type: Type::Resistance,
                });
            }
            if !resistances.is_const()
                && let Some(slice) = initial_edge_resistances
            {
                buf.edge_resistances.copy_from_slice(slice);
            } else {
                resistances.calculate(FunctionArgs {
                    edge_value_and_type: EdgeValueAndTypeMut {
                        values: buf.edge_resistances.as_mut_slice(),
                        edge_types,
                        value_type: Type::Resistance,
                    },
                    edge_voltages: buf.edge_voltages.as_slice(),
                    edge_currents: buf.edge_currents.as_slice(),
                });
            }
            Self::validate_resistances(edge_types, &buf.edge_resistances)?;

            Self::prepare_coefficient_values(
                edge_types,
                &buf.edge_resistances,
                &mut buf.coefficient_values,
            );
            coefficient_matrix.calculate(&buf.coefficient_values, config.parallelism);

            network_excitation.calculate(
                buf.edge_currents.as_slice(),
                buf.edge_voltages.as_slice(),
                current_src,
                voltage_src,
                edge_types,
                config.parallelism.matrix_vector_product,
            );
            if !network_excitation
                .network()
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(SolveError::NonFiniteEvaluation);
            }

            // Block 2: Solve for the mesh current vector
            // Store the values of b in x, since the direct solver replaces b in Ax = b with x.
            if let Some(previous) = initial_unknowns {
                buf.x.copy_from_slice(previous);
            } else {
                buf.x.copy_from_slice(network_excitation.network());
            }

            if initial_unknowns.is_none() {
                buf.jac
                    .as_mut_slice()
                    .copy_from_slice(coefficient_matrix.coefficient_matrix().as_slice());
                if buf.jac.iter().any(|value| !value.is_finite()) {
                    return Err(SolveError::NonFiniteEvaluation);
                }
                if !crate::linalg::solve(&mut buf.lu, &mut buf.jac, &mut buf.x, config.parallelism)
                {
                    return Err(SolveError::SingularJacobian);
                }
            }

            // Block 3: Store initial resistances values for the "-1" iteration
            buf.edge_resistances_prev
                .as_mut_slice()
                .copy_from_slice(buf.edge_resistances.as_slice());
        }

        Ok(())
    }

    /// Iterate the selected algorithm at one source scale.
    ///
    /// Each stage constructs a fresh algorithm instance, so runtime state such
    /// as Anderson history cannot leak between source levels or retries.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn solve_stage<'j>(
        &mut self,
        resistances: Resistances,
        current_src: CurrentSources,
        voltage_src: VoltageSources,
        initial_edge_resistances: Option<&[f64]>,
        initial_edge_currents: Option<&[f64]>,
        initial_unknowns: Option<&[f64]>,
        jacobian: Option<&mut (dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'j)>,
        source_scale: f64,
        config: &SolverConfig,
    ) -> Result<usize, SolveError> {
        config.validate()?;
        let mut solver = config.algorithm.initialize(jacobian)?;
        self.initialize_stage(
            &resistances,
            &current_src,
            &voltage_src,
            initial_edge_resistances,
            initial_edge_currents,
            initial_unknowns,
            source_scale,
            config,
        )?;
        let current_equation_count = self.current_equation_count();
        let mut context = IterationContext::new(
            self,
            resistances,
            current_src,
            voltage_src,
            config,
            current_equation_count,
        );
        let mut iteration = 0;
        loop {
            context.evaluate()?;
            if context.has_converged() {
                break;
            }
            iteration += 1;
            if iteration >= config.maxiter {
                return Err(SolveError::MaxIterReached(config.maxiter));
            }
            solver.step(&mut context)?;
        }
        Ok(iteration)
    }
}

// ==========================================================================

/**
Solver parameters used in the [`NetworkAnalysis::solve`] function.

For a nonlinear network, the solver starts with estimates for the unknown
currents and voltages, calculates the resulting component values, and repeats
the calculation until the network equations are satisfied closely enough.
This configuration controls which update method is used, how close the
equations must be to accept a result, and how much work is allowed.

# Choosing an algorithm

The default algorithm is Newton–Raphson with backtracking. It often converges
quickly, but its numerical derivative calculation requires extra network
evaluations. Picard iteration is a simpler alternative that avoids derivatives
but may need more iterations or may oscillate. Anderson acceleration uses
recent Picard results to improve progress, at the cost of additional memory.
See [`SolverAlgorithm`] for further explanation and references. No algorithm
is guaranteed to converge for every network.

# Tolerances

The solver cannot generally satisfy every network equation exactly using
floating-point arithmetic and iterative calculations. Tolerances specify how
small the mismatch must be before the solver accepts the solution. For example,
current balance at a node ideally sums to zero; the current tolerance specifies
how close that sum must be. Smaller tolerances demand a closer match and may
require more iterations or prevent a difficult solve from completing.

The absolute current and voltage tolerances are expressed in amperes and volts
for electrical networks. In magnetic, thermal, or other network applications,
they apply to the corresponding current-like and voltage-like equation
quantities in the units used by the model. Choose absolute tolerances that are
meaningful for those quantities; electrical defaults may not be appropriate.
The relative tolerance is useful across equations whose values have different
magnitudes. A relative tolerance of `1e-3` does not guarantee that every
reported current or voltage is accurate to 0.1%; it limits equation residuals.

The solver accepts a result when every equation residual `rᵢ = (A x - b)ᵢ`
satisfies
`|rᵢ| <= atolᵢ + relative_tolerance * max(|(A x)ᵢ|, |bᵢ|)`.
`atolᵢ` is `absolute_current_tolerance` for current-equation rows and
`absolute_voltage_tolerance` for voltage-equation rows. In mesh analysis,
current-source mesh equations come first, followed by voltage equations. In
nodal analysis, node current-balance equations come first, followed by
voltage-source and resistor voltage-law equations. The corresponding mesh
system has current-source mesh equations first, followed by mesh voltage
equations and resistor voltage-law equations. These tolerances are inspired by
the `RELTOL`, `ABSTOL`, and `VNTOL` tolerances documented in the
[ngspice User's Manual, §1.4, “Convergence”](https://ngspice.sourceforge.io/docs/ngspice-html-manual/manual.xhtml#magicparlabel-269),
but the solver applies them to equation residuals; ngspice's convergence
checks are not identical.

# Other settings

`maxiter` limits the number of nonlinear corrections at each source level.
Increasing it allows the solver to try longer, but does not make a
non-convergent network converge. Source stepping is an optional aid for
difficult nonlinear solves; see [`SourceStepping`] for its operation and
limitations. Parallelism thresholds control when the solver uses multiple
threads; leave them at their defaults unless you are tuning performance for
your network sizes and hardware.

# Features

This struct can be serialized and deserialized with
[serde](https://crates.io/crates/serde) when the `serde` feature is enabled.

*/
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SolverConfig {
    /// Method used to update the solution estimate for nonlinear networks.
    /// Constant networks are solved directly.
    pub algorithm: SolverAlgorithm,
    /// Whether source strengths are increased gradually to help solve a
    /// difficult nonlinear network.
    pub source_stepping: SourceStepping,
    /// Allowed equation mismatch relative to equation magnitude. Default is
    /// `1e-3`; this does not directly limit the error in every reported value.
    pub relative_tolerance: f64,
    /// Absolute allowed mismatch in current equations, in amperes for
    /// electrical networks. Choose suitable model units and scale for other
    /// physical domains. Default is `1e-12`.
    pub absolute_current_tolerance: f64,
    /// Absolute allowed mismatch in voltage equations, in volts for electrical
    /// networks. Choose suitable model units and scale for other physical
    /// domains. Default is `1e-6`.
    pub absolute_voltage_tolerance: f64,
    /// Maximum nonlinear iterations allowed at each source level.
    /// Defaults to 200.
    pub maxiter: usize,
    /// Work thresholds controlling when solver-owned operations use parallelism.
    #[cfg_attr(feature = "serde", serde(default))]
    pub parallelism: ParallelismThresholds,
}

/// Work thresholds for parallel linear algebra operations.
///
/// Each operation runs sequentially below its threshold and may use parallel
/// execution at or above it. A threshold of `0` always permits parallelism;
/// `usize::MAX` disables it. Equation-count thresholds apply to factorization
/// and triangular solves; element-count thresholds apply to matrix-vector
/// products and coefficient assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ParallelismThresholds {
    /// Minimum equation count for parallel LU factorization.
    pub lu_factorization: usize,
    /// Minimum equation count for parallel LU solve.
    pub lu_solve: usize,
    /// Minimum number of matrix elements for parallel matrix-vector products.
    pub matrix_vector_product: usize,
    /// Minimum coupling coefficient count for parallel coefficient assembly.
    pub coefficient_assembly: usize,
}

impl ParallelismThresholds {
    /// Thresholds that keep solver-owned operations sequential.
    pub const fn sequential() -> Self {
        Self {
            lu_factorization: usize::MAX,
            lu_solve: usize::MAX,
            matrix_vector_product: usize::MAX,
            coefficient_assembly: usize::MAX,
        }
    }

    /// Thresholds that permit parallel execution for every operation.
    pub const fn parallel() -> Self {
        Self {
            lu_factorization: 0,
            lu_solve: 0,
            matrix_vector_product: 0,
            coefficient_assembly: 0,
        }
    }
}

impl Default for ParallelismThresholds {
    fn default() -> Self {
        Self {
            lu_factorization: 128,
            lu_solve: 256,
            matrix_vector_product: 16_384,
            coefficient_assembly: 1_000_000,
        }
    }
}

impl SolverConfig {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        let valid_positive = |value: f64| value.is_finite() && value > 0.0;
        if self.maxiter == 0
            || !valid_positive(self.absolute_current_tolerance)
            || !valid_positive(self.absolute_voltage_tolerance)
            || !self.relative_tolerance.is_finite()
            || self.relative_tolerance < 0.0
        {
            return Err(SolveError::InvalidSolverConfig);
        }
        self.algorithm.validate()?;
        self.source_stepping.validate()?;
        Ok(())
    }

    pub(crate) fn scaled_residual_norm(
        &self,
        residuals: &[f64],
        excitations: &[f64],
        current_equation_count: usize,
        source_scale: f64,
    ) -> f64 {
        residuals
            .iter()
            .zip(excitations)
            .enumerate()
            .map(|(row, (&residual, &excitation))| {
                let b = source_scale * excitation;
                let lhs = residual + b;
                if !residual.is_finite() || !b.is_finite() || !lhs.is_finite() {
                    return f64::INFINITY;
                }
                let atol = if row < current_equation_count {
                    self.absolute_current_tolerance
                } else {
                    self.absolute_voltage_tolerance
                };
                let bound = atol + self.relative_tolerance * lhs.abs().max(b.abs());
                if !bound.is_finite() {
                    f64::INFINITY
                } else {
                    residual.abs() / bound
                }
            })
            .fold(0.0_f64, f64::max)
    }

    /**
    Tests whether each residual satisfies the absolute and relative convergence
    criterion for its equation type.
    */
    #[inline]
    pub(crate) fn is_root(
        &self,
        residuals: &[f64],
        excitations: &[f64],
        current_equation_count: usize,
        excitation_scale: f64,
    ) -> bool {
        residuals
            .iter()
            .zip(excitations)
            .enumerate()
            .all(|(row, (&residual, &excitation))| {
                let excitation = excitation_scale * excitation;
                let lhs = residual + excitation;
                if !residual.is_finite() || !excitation.is_finite() || !lhs.is_finite() {
                    return false;
                }

                let absolute_tolerance = if row < current_equation_count {
                    self.absolute_current_tolerance
                } else {
                    self.absolute_voltage_tolerance
                };
                let scale = lhs.abs().max(excitation.abs());
                residual.abs() <= absolute_tolerance + self.relative_tolerance * scale
            })
    }
}

impl Default for SolverConfig {
    /**
    Creates a default [`SolverConfig`]. See the docstring of the struct for the
    default parameters values.
     */
    fn default() -> Self {
        Self {
            algorithm: SolverAlgorithm::default(),
            source_stepping: SourceStepping::default(),
            relative_tolerance: 1e-3,
            absolute_current_tolerance: 1e-12,
            absolute_voltage_tolerance: 1e-6,
            maxiter: 200,
            parallelism: ParallelismThresholds::default(),
        }
    }
}

/**
This struct is used to create the type alias [`CurrentSources`] of
[`EdgeValueInputs`]. It is usually not necessary to construct it directly.
Please see the docstring of [`EdgeValueInputs`] for details.
 */
#[derive(Clone, Copy)]
pub struct CurrentSource;

/**
This struct is used to create the type alias [`VoltageSources`] of
[`EdgeValueInputs`]. It is usually not necessary to construct it directly.
Please see the docstring of [`EdgeValueInputs`] for details.
 */
#[derive(Clone, Copy)]
pub struct VoltageSource;

/**
This struct is used to create the type alias [`Resistances`] of
[`EdgeValueInputs`]. It is usually not necessary to construct it directly.
Please see the docstring of [`EdgeValueInputs`] for details.
 */
#[derive(Clone, Copy)]
pub struct Resistance;

/**
This trait describes how to convert the types [`CurrentSource`],
[`VoltageSource`] and [`Resistance`] into variants of [`Type`]. It is usually
not necessary to implement it for your own types or to use its methods.
 */
pub trait DeriveEdgeType: Clone + Copy {
    /**
    Returns the corresponding [`Type`] variant of `Self`.
     */
    fn as_type() -> Type;
}

impl DeriveEdgeType for Resistance {
    fn as_type() -> Type {
        Type::Resistance
    }
}

impl DeriveEdgeType for CurrentSource {
    fn as_type() -> Type {
        Type::Current
    }
}

impl DeriveEdgeType for VoltageSource {
    fn as_type() -> Type {
        Type::Voltage
    }
}

/**
Type alias of [`EdgeValueInputs`] used for resistances. Please see the docstring
of [`EdgeValueInputs`] for details.
 */
pub type Resistances<'a> = EdgeValueInputs<'a, Resistance>;

/**
Type alias of [`EdgeValueInputs`] used for current sources. Please see the
docstring of [`EdgeValueInputs`] for details.
 */
pub type CurrentSources<'a> = EdgeValueInputs<'a, CurrentSource>;

/**
Type alias of [`EdgeValueInputs`] used for voltage sources. Please see the
docstring of [`EdgeValueInputs`] for details.
 */
pub type VoltageSources<'a> = EdgeValueInputs<'a, VoltageSource>;

/**
Enum defining the edge input values for current / voltage excitations or
resistances as either constants or via functions.

Resistance values must always be strictly positive (larger than zero).
 */
#[derive(Clone, Copy)]
pub enum EdgeValueInputs<'a, T: DeriveEdgeType> {
    /**
    If all current / voltage excitations or resistances are constant, it can be
    convenient to provide their values as a slice. This slice has to fulfill the
    following constraints:

    - Its length must be equal to the number of edges.
    - If an edge has another type, its corresponding entry must be zero.
    - If an edge is a resistance, its corresponding slice entry must be larger
      than zero.

    These conditions are checked at the start of a call to
    [`NetworkAnalysis::solve`] and a [`SolveError`] is returned if they're not
    fulfilled.
     */
    Slice(&'a [f64]),
    /**
    This is an alternative to [`EdgeValueInputs::Slice`] where the values are
    provided directly together with their indices as a tuple `(index, value)` -
    useful if the network does not contain many current / voltage excitations or
    resistances.

    For example, these two `Resistances` lead in the same resultat when used in
    a `solve` call:
    ```
    use network_analysis::Resistances;

    let res1 = Resistances::Slice(&[0.0, 0.0, 1.0, 2.0, 0.0]);
    let res1 = Resistances::IdxAndVals(&[(2, 1.0f64), (3, 2.0f64)]);
    ```

    The indices have to fulfill the following constraints:

    - They must be within bounds (i.e. smaller than the number of edges)-
    - They must not contain duplicates.
    - They must not index edges of a different type.

    Additionally, the values must always be larger than zero. These conditions
    are checked at the start of a call to [`NetworkAnalysis::solve`] and a
    [`SolveError`] is returned if they're not fulfilled.
     */
    IdxAndVals(&'a [(usize, f64)]),
    /**
    This variant can be used to represent variable resistances - for example,
    resistances whose value depends on the current going through them. It wraps
    a user-provided function pointer which takes a single argument
    [`FunctionArgs`]. This argument contains the edge currents and voltages of
    the current iteration and a [`EdgeValueAndTypeMut`] wrapper over a mutable
    edge resistance slice. See [`EdgeValueAndTypeMut::iter_mut`] for an example.
    */
    Function(&'a dyn Fn(FunctionArgs<'_>)),
    /**
    If no edges of the specified type exist within the network, this variant can
    be used. The `PhantomData` marker is needed to specify the edge type
    (current source, voltage source or resistance).
     */
    None(PhantomData<T>),
}

impl<'a, T: DeriveEdgeType> EdgeValueInputs<'a, T> {
    /**
    Creates the `EdgeValueInputs::None` variant without the need of explicitly
    providing `PhantomData` as input.
     */
    pub fn none() -> Self {
        Self::None(PhantomData)
    }

    /**
    Checks if `self` is valid according to the constraints outlined in the
    docstrings of the variants.
     */
    pub fn check(&self, edge_types: &[Type]) -> Result<(), SolveError> {
        let edge_count = edge_types.len();
        match self {
            EdgeValueInputs::Slice(slice) => {
                let type_of_self = T::as_type();
                if slice.len() != edge_count {
                    return Err(SolveError::SliceWrongLength {
                        slice_type: type_of_self,
                        slice_length: slice.len(),
                        edge_count,
                    });
                }
                for (idx, (val, edge_type)) in slice
                    .iter()
                    .cloned()
                    .zip(edge_types.iter().cloned())
                    .enumerate()
                {
                    if edge_type == type_of_self {
                        if type_of_self == Type::Resistance && val <= 0.0 {
                            return Err(SolveError::NonPositiveResistance { val, idx });
                        }
                    } else {
                        if val != 0.0 && edge_type != type_of_self {
                            return Err(SolveError::NonzeroForMismatchedEdgeType {
                                val,
                                idx,
                                edge_type_at_idx: edge_type,
                                edge_type_check: type_of_self,
                            });
                        }
                    }
                }
            }
            EdgeValueInputs::IdxAndVals(items) => {
                let type_of_self = T::as_type();
                for (idx, val) in items.iter().cloned() {
                    if idx >= edge_count {
                        return Err(SolveError::OutOfBoundsIdx {
                            idx_and_val_type: type_of_self,
                            idx,
                            edge_count,
                        });
                    }
                    if val < 0.0 {
                        return Err(SolveError::NonPositiveResistance { val, idx });
                    }

                    let quantity = edge_types[idx];
                    if val != 0.0 && quantity != type_of_self {
                        return Err(SolveError::NonzeroForMismatchedEdgeType {
                            val,
                            idx,
                            edge_type_at_idx: quantity,
                            edge_type_check: type_of_self,
                        });
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }

    /**
    Populates the edge values given in `args` (field
    `edge_value_and_type.values`) using `self`.

    # Examples
    ```
    use network_analysis::{Type, EdgeValueAndTypeMut, FunctionArgs, Resistances};

    fn resistance_calc(mut input: FunctionArgs<'_>) {
        for (idx, resistance) in input.edge_value_and_type.iter_mut() {
            // SAFETY: When using `FunctionArgs`, the indices returned by the iterator are guaranteed to be in bounds of the edge slices.
            let edge_current = unsafe{input.edge_currents.get_unchecked(idx)};
            *resistance = 1.0 + edge_current.powi(2);
        }
    }

    let resistances = &mut [0.0, 0.0, 0.0, 0.0];
    let edge_types = &[Type::Resistance, Type::Voltage, Type::Resistance, Type::Resistance];
    let edge_value_and_type = EdgeValueAndTypeMut {
        values: resistances,
        edge_types,
        value_type: Type::Resistance // Filter for resistances
    };

    // This struct is provided `NetworkAnalysis::solve` when using it for analyzing a network
    let input = FunctionArgs {
        edge_value_and_type,
        edge_currents: &[1.0, 2.0, 3.0, 4.0], // Arbitrary numbers
        edge_voltages: &[1.0, 2.0, 3.0, 4.0], // Arbitrary numbers
    };

    let resistance_enum = Resistances::Function(&resistance_calc);

    resistance_enum.calculate(input);

    // Check the populated values
    assert_eq!(resistances[0], 2.0);
    assert_eq!(resistances[1], 0.0); // Filtered out
    assert_eq!(resistances[2], 10.0);
    assert_eq!(resistances[3], 17.0);
    ```

     */
    pub fn calculate(&self, args: FunctionArgs<'_>) {
        match self {
            EdgeValueInputs::Slice(slice) => {
                for (dst, src) in args.edge_value_and_type.values.iter_mut().zip(slice.iter()) {
                    /*
                    If the slice value is zero, the old entry should be kept.
                    This is checked here branchless.
                    */
                    *dst = *src + *dst * ((*src == 0.0) as u8 as f64);
                }
            }
            EdgeValueInputs::IdxAndVals(items) => {
                for (idx, val) in items.iter() {
                    // SAFETY: At the beginning of the solve call, it was asserted that all indices are valid
                    let res_ref =
                        unsafe { args.edge_value_and_type.values.get_unchecked_mut(*idx) };
                    *res_ref = *val;
                }
            }
            EdgeValueInputs::Function(fun) => {
                fun(args);
            }
            EdgeValueInputs::None(PhantomData) => (),
        }
    }

    /**
    Returns true, if the excitation is constant (true for all enum variants
    except [`EdgeValueInputs::Function`]).

    # Examples
    ```
    use network_analysis::{FunctionArgs, Resistances, CurrentSources, VoltageSources};

    fn resistance_calc(mut input: FunctionArgs<'_>) {
        for (idx, resistance) in input.edge_value_and_type.iter_mut() {
            // SAFETY: When using `FunctionArgs`, the indices returned by the iterator are guaranteed to be in bounds of the edge slices.
            let edge_current = unsafe{input.edge_currents.get_unchecked(idx)};
            *resistance = 1.0 + edge_current.powi(2);
        }
    }

    assert!(VoltageSources::Slice(&[]).is_const());
    assert!(CurrentSources::IdxAndVals(&[]).is_const());
    assert!(!Resistances::Function(&resistance_calc).is_const());
    ```
     */
    pub fn is_const(&self) -> bool {
        !matches!(self, EdgeValueInputs::Function(_))
    }
}

/// Mesh-current or modified-node analysis formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalysisMethod {
    /// Mesh-current analysis.
    Mesh,
    /// Modified nodal analysis.
    Nodal,
}

/**
A struct containing information about the nonlinear equation system (both its
general structure and the concrete values of its component). [`State`] provides
this information to a user-supplied Jacobian calculation function.

The network solver tries to solve `A * x = b`, where `A` is the coefficient
matrix, `x` contains the unknowns, and `b` contains current and voltage
excitations. Mesh analysis uses mesh currents, plus explicit resistor voltages
for function-based resistances. Nodal analysis uses node potentials and
voltage-source currents, plus explicit resistor currents for function-based
resistances. See [`State::unknowns`] for the order of those unknowns.

This is equivalent to searching for `A * x - b = 0`, so the
Newton–Raphson root-finding algorithm can be applied. This requires calculating
the Jacobian, where every equation of the system is derived by every value of
`x` (see <https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant>). By
default, the network solver uses a finite differences approximation of the
Jacobian, but providing an analytical calculation method function can return
better results with regards to the number of iterations needed.

The mutable Jacobian view passed to a custom callback has unspecified initial
contents. The callback must assign every element, including zeros, and must not
rely on values from a previous iteration. The solver may reuse this storage for
linear algebra operations.

The following example shows how to write a custom Jacobian calculation function.
```
use network_analysis::*;

// Three parallel edges: a 2 V source, R(v) = 1 + v², and a 1 Ω resistor.
let network = Network::from_node_edges(&[
    NodeEdge::new(0, 1, Type::Voltage),
    NodeEdge::new(0, 1, Type::Resistance),
    NodeEdge::new(0, 1, Type::Resistance),
]).unwrap();
let mut analysis = MeshAnalysis::new(&network);
let resistance_law = |mut args: FunctionArgs<'_>| {
    for (edge, resistance) in args.edge_value_and_type.iter_mut() {
        *resistance = if edge == 1 {
            1.0 + args.edge_voltages[edge].powi(2)
        } else {
            1.0
        };
    }
};
let config = SolverConfig::default();

// Two mesh currents followed by resistor voltages in edge order.
let mut jacobian = |mut output: MatrixViewMut<'_>, state: State<'_>| {
    assert_eq!(state.analysis_method(), AnalysisMethod::Mesh);
    assert_eq!(output.shape(), (4, 4));
    // Every element, including zeros, must be written.
    for col in 0..4 {
        for row in 0..4 {
            output[(row, col)] = state.coefficient_matrix()[(row, col)];
        }
    }
    // The voltage-law residual for edge 1 is
    // v₁ - (1 + v₁²) i₁. Its derivative with respect to v₁
    // adds -2 v₁ i₁ to the coefficient matrix's unit diagonal.
    output[(2, 2)] -= 2.0 * state.edge_voltages()[1] * state.edge_currents()[1];
};
let solution = analysis
    .with_custom_jacobian(&mut jacobian)
    .solve(Resistances::Function(&resistance_law), CurrentSources::none(),
        VoltageSources::Slice(&[2.0, 0.0, 0.0]), &config)
    .unwrap();
assert!((solution.currents()[1] - 0.4).abs() < 1e-8);
```
*/
/// Immutable snapshot of the nonlinear system state passed to a custom
/// Jacobian.
///
/// Matrix accessors and iterators follow the column-major ordering documented
/// by [`MatrixView`]. Vector accessors return ordinary slices.
pub struct State<'a> {
    method: AnalysisMethod,
    coefficient_matrix: &'a [f64],
    coefficient_matrix_shape: (usize, usize),
    unknowns: &'a [f64],
    excitation: &'a [f64],
    edge_to_system: &'a [f64],
    edge_to_system_shape: (usize, usize),
    unknowns_to_edges: &'a [f64],
    unknowns_to_edges_shape: (usize, usize),
    resistance_coupling: &'a ResistanceCoupling,
    edge_types: &'a [Type],
    edge_resistances: &'a [f64],
    edge_resistances_prev: &'a [f64],
    edge_currents: &'a [f64],
    edge_currents_prev: &'a [f64],
    edge_voltages: &'a [f64],
    edge_voltages_prev: &'a [f64],
}

impl<'a> State<'a> {
    /// Analysis formulation represented by this state.
    pub fn analysis_method(&self) -> AnalysisMethod {
        self.method
    }
    /// Coefficient matrix `A` in `A * x = b`.
    pub fn coefficient_matrix(&self) -> MatrixView<'a> {
        MatrixView::new(
            self.coefficient_matrix,
            self.coefficient_matrix_shape.0,
            self.coefficient_matrix_shape.1,
        )
    }
    /// Current unknown vector `x`.
    ///
    /// Mesh analysis uses mesh currents (current-source meshes first), then,
    /// for function-based resistances, resistor voltages in edge order. Its
    /// first rows prescribe current-source mesh currents; the remaining mesh
    /// rows enforce voltage sums and the extra rows enforce
    /// `resistor_voltage = resistance * edge_current`.
    ///
    /// Nodal analysis uses node potentials (excluding the reference node),
    /// then voltage-source currents in edge order. With function-based
    /// resistances, resistor currents in edge order follow the voltage-source
    /// currents. Its extra rows enforce
    /// `edge_voltage = resistance * resistor_current`.
    pub fn unknowns(&self) -> &'a [f64] {
        self.unknowns
    }
    /// Excitation vector `b`.
    pub fn excitation(&self) -> &'a [f64] {
        self.excitation
    }
    /// Structural coupling between edges and equations.
    pub fn edge_to_system(&self) -> MatrixView<'a> {
        MatrixView::new(
            self.edge_to_system,
            self.edge_to_system_shape.0,
            self.edge_to_system_shape.1,
        )
    }
    /// Transformation from unknowns to edge currents (mesh) or voltages
    /// (nodal). In either augmented system, the columns for added resistor
    /// unknowns are zero: mesh currents determine edge currents, while
    /// nodal potentials determine edge voltages.
    pub fn unknowns_to_edges(&self) -> MatrixView<'a> {
        MatrixView::new(
            self.unknowns_to_edges,
            self.unknowns_to_edges_shape.0,
            self.unknowns_to_edges_shape.1,
        )
    }
    /// Per-edge coupling coefficients for the resistance- or
    /// conductance-dependent matrix.
    pub fn resistance_coupling(&self) -> &'a ResistanceCoupling {
        self.resistance_coupling
    }
    /// Edge types.
    pub fn edge_types(&self) -> &'a [Type] {
        self.edge_types
    }
    /// Edge resistances in the current iteration.
    pub fn edge_resistances(&self) -> &'a [f64] {
        self.edge_resistances
    }
    /// Edge resistances in the previous iteration.
    pub fn edge_resistances_prev(&self) -> &'a [f64] {
        self.edge_resistances_prev
    }
    /// Edge currents in the current iteration.
    pub fn edge_currents(&self) -> &'a [f64] {
        self.edge_currents
    }
    /// Edge currents in the previous iteration.
    pub fn edge_currents_prev(&self) -> &'a [f64] {
        self.edge_currents_prev
    }
    /// Edge voltages in the current iteration.
    pub fn edge_voltages(&self) -> &'a [f64] {
        self.edge_voltages
    }
    /// Edge voltages in the previous iteration.
    pub fn edge_voltages_prev(&self) -> &'a [f64] {
        self.edge_voltages_prev
    }
}

/**
Edge-wise coupling coefficients indexed by a two-dimensional matrix.

Each logical entry `(row, column)` is a slice indexed by network edge. Its
values are dimensionless coefficients used to assemble the network system
matrix. Entries and `iter()` are ordered column-major; coefficients within
each entry are in edge-index order.

An empty slice means that an entry has no resistance-dependent contribution.
It is distinct from a populated slice containing only zeros. In mesh analysis,
the leading rows for current-source meshes are empty. Other rows, including
entries whose coefficients happen to be zero, have one coefficient per edge.

The implementation stores populated entries in one flat allocation, ordered
by column, then populated row, then edge. Leading empty rows are implicit and
therefore consume no storage. This layout reduces allocation overhead and
keeps each entry's edge coefficients contiguous.

For example, a 3-by-2 matrix with four edges per populated entry and one
leading empty row has the logical form:

```text
             column 0     column 1
row 0           []           []
row 1        [a,b,c,d]    [i,j,k,l]
row 2        [e,f,g,h]    [m,n,o,p]
```

Its backing allocation is
`[a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p]`.
*/
#[derive(Debug, Clone)]
pub struct ResistanceCoupling {
    /// Coefficients stored by column, then row, then edge.
    entries: Vec<f64>,
    nrows: usize,
    ncols: usize,
    edge_count: usize,
    first_populated_row: usize,
}

impl ResistanceCoupling {
    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }
    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }
    /// Number of edges represented by each nonempty coefficient slice.
    pub fn edge_count(&self) -> usize {
        self.edge_count
    }
    /// Iterates over coefficient slices in column-major order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        (0..self.nrows * self.ncols).map(move |index| self.entry_at_linear(index))
    }
    /// Returns the coefficient slice at `(row, column)`, or `None` if out of
    /// bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<&[f64]> {
        if row < self.nrows && col < self.ncols {
            Some(self.entry_at_linear(col * self.nrows + row))
        } else {
            None
        }
    }

    /// Create a flattened coupling matrix with `first_populated_row` empty rows.
    pub(crate) fn new(
        nrows: usize,
        ncols: usize,
        edge_count: usize,
        first_populated_row: usize,
    ) -> Self {
        assert!(first_populated_row <= nrows);
        let entries = vec![0.0; (nrows - first_populated_row) * ncols * edge_count];
        Self {
            entries,
            nrows,
            ncols,
            edge_count,
            first_populated_row,
        }
    }

    pub(crate) fn entry_mut(&mut self, row: usize, col: usize) -> &mut [f64] {
        assert!(row >= self.first_populated_row);
        let populated_rows = self.nrows - self.first_populated_row;
        let start = (col * populated_rows + row - self.first_populated_row) * self.edge_count;
        &mut self.entries[start..start + self.edge_count]
    }

    fn entry_at_linear(&self, index: usize) -> &[f64] {
        let row = index % self.nrows.max(1);
        let col = index / self.nrows.max(1);
        if row < self.first_populated_row {
            return &[];
        }
        let populated_rows = self.nrows - self.first_populated_row;
        let start = (col * populated_rows + row - self.first_populated_row) * self.edge_count;
        &self.entries[start..start + self.edge_count]
    }
}

impl Index<(usize, usize)> for ResistanceCoupling {
    type Output = [f64];
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.get(row, col)
            .expect("resistance coupling index out of bounds")
    }
}

/**
Struct to calculate the coefficient / system matrix (the `A` in `A * x = b`).
 */
#[derive(Debug, Clone)]
pub(crate) struct CoefficientMatrix {
    coefficient_matrix: Matrix<f64>,
    baseline: Vec<f64>,
    edge_to_network_resistance: Arc<ResistanceCoupling>,
}

impl CoefficientMatrix {
    pub(crate) fn new(
        coefficient_matrix: Matrix<f64>,
        edge_to_network_resistance: ResistanceCoupling,
    ) -> Self {
        let edge_to_network_resistance = Arc::new(edge_to_network_resistance);
        assert!(coefficient_matrix.ncols() >= edge_to_network_resistance.ncols());
        assert!(coefficient_matrix.nrows() >= edge_to_network_resistance.nrows());
        Self {
            baseline: coefficient_matrix.as_slice().to_vec(),
            coefficient_matrix,
            edge_to_network_resistance,
        }
    }

    /**
    Update the internally cached network coefficient matrix
    (`self.coefficient_matrix`) and return a reference to it.

    Returns `(edge_resistances, coefficient_matrix)`.
     */
    pub(crate) fn calculate(
        &mut self,
        coefficient_values: &[f64],
        thresholds: ParallelismThresholds,
    ) -> &Matrix<f64> {
        let coupling = &self.edge_to_network_resistance;
        let rows = coupling.nrows();
        let cols = coupling.ncols();
        let work = rows
            .saturating_mul(cols)
            .saturating_mul(coupling.edge_count());
        let matrix_rows = self.coefficient_matrix.nrows().max(1);
        let baseline = &self.baseline;
        let calculate_column = |col: usize, column: &mut [f64]| {
            for (row, coefficient) in column.iter_mut().take(rows).enumerate() {
                let values = &coupling[(row, col)];
                if !values.is_empty() {
                    *coefficient = baseline[col * matrix_rows + row]
                        + values
                            .iter()
                            .zip(coefficient_values)
                            .map(|(coupling, value)| value * coupling)
                            .sum::<f64>();
                }
            }
        };
        if work >= thresholds.coefficient_assembly {
            self.coefficient_matrix
                .par_columns_mut()
                .take(cols)
                .enumerate()
                .for_each(|(col, column)| calculate_column(col, column));
        } else {
            for (col, column) in self
                .coefficient_matrix
                .as_mut_slice()
                .chunks_mut(matrix_rows)
                .take(cols)
                .enumerate()
            {
                calculate_column(col, column);
            }
        }
        &self.coefficient_matrix
    }

    pub(crate) fn edge_to_network_resistance_arc(&self) -> &Arc<ResistanceCoupling> {
        &self.edge_to_network_resistance
    }

    pub(crate) fn coefficient_matrix(&self) -> &Matrix<f64> {
        &self.coefficient_matrix
    }
}

/**
Struct to calculate the edge-wise excitation and converting it into a network
excitation (the `b` in `A * x = b`).
 */
#[derive(Debug, Clone)]
pub(crate) struct NetworkExcitation {
    constant: bool,
    scale: f64,
    network: Vec<f64>,
    edges: Vec<f64>,
    conversion: Matrix<f64>, // Convert from edge to network excitation
}

impl NetworkExcitation {
    pub(crate) fn new(conversion: Matrix<f64>) -> Self {
        let edges = vec![0.0; conversion.ncols()];
        let network = vec![0.0; conversion.nrows()];
        Self {
            constant: false,
            scale: 1.0,
            network,
            edges,
            conversion,
        }
    }

    pub(crate) fn conversion(&self) -> &Matrix<f64> {
        &self.conversion
    }

    /**
    Update the internally cached network excitation (`self.network`) and return
    a reference to it.
     */
    pub(crate) fn calculate(
        &mut self,
        edge_currents: &[f64],
        edge_voltages: &[f64],
        current_src: &CurrentSources,
        voltage_src: &VoltageSources,
        edge_types: &[Type],
        threshold: usize,
    ) -> &Vec<f64> {
        if self.constant {
            return &self.network;
        }

        // A prior call may have scaled the edge values. Recompute each
        // excitation from scratch so partial input slices do not compound it.
        self.edges.fill(0.0);
        current_src.calculate(FunctionArgs {
            edge_value_and_type: EdgeValueAndTypeMut {
                values: self.edges.as_mut_slice(),
                edge_types,
                value_type: Type::Current,
            },
            edge_voltages,
            edge_currents,
        });
        voltage_src.calculate(FunctionArgs {
            edge_value_and_type: EdgeValueAndTypeMut {
                values: self.edges.as_mut_slice(),
                edge_types,
                value_type: Type::Voltage,
            },
            edge_voltages,
            edge_currents,
        });

        // Invert voltage sources
        for (val, edge_type) in self.edges.iter_mut().zip(edge_types.iter()) {
            *val *= self.scale;
            if *edge_type == Type::Voltage {
                *val = -*val;
            }
        }

        // Transform the edge excitation into the network excitation
        crate::linalg::gemv(&mut self.network, &self.conversion, &self.edges, threshold);

        &self.network
    }

    /**
    This function needs to run at the begin of each solve call.
     */
    pub(crate) fn init_solve(
        &mut self,
        current_src: &CurrentSources,
        voltage_src: &VoltageSources,
        edge_types: &[Type],
        scale: f64,
        threshold: usize,
    ) {
        self.scale = scale;
        // Reset the vectors from previous solve calls
        self.edges.iter_mut().for_each(|elem| *elem = 0.0);
        self.network.iter_mut().for_each(|elem| *elem = 0.0);

        // If the excitation is constant, precalculate the network excitation and cache it.
        self.constant = current_src.is_const() && voltage_src.is_const();
        if self.constant {
            // The edge voltages and currents are not needed when the excitation is constant
            current_src.calculate(FunctionArgs {
                edge_value_and_type: EdgeValueAndTypeMut {
                    values: self.edges.as_mut_slice(),
                    edge_types,
                    value_type: Type::Current,
                },
                edge_voltages: &[],
                edge_currents: &[],
            });
            voltage_src.calculate(FunctionArgs {
                edge_value_and_type: EdgeValueAndTypeMut {
                    values: self.edges.as_mut_slice(),
                    edge_types,
                    value_type: Type::Voltage,
                },
                edge_voltages: &[],
                edge_currents: &[],
            });

            for (val, edge_type) in self.edges.iter_mut().zip(edge_types.iter()) {
                *val *= scale;
                if *edge_type == Type::Voltage {
                    *val = -*val;
                }
            }

            // Transform the edge excitation into the mesh excitation
            crate::linalg::gemv(&mut self.network, &self.conversion, &self.edges, threshold);
        }
    }

    /**
    Returns the cached network excitation vector (the `b` in `A * x = b`).
     */
    pub(crate) fn network(&self) -> &Vec<f64> {
        &self.network
    }

    /**
    Returns the edgewise excitation (both current and voltage excitation).
     */
    pub(crate) fn edges(&self) -> &Vec<f64> {
        &self.edges
    }
}

/**
Buffers needed for both mesh analysis and nodal analysis.
 */
#[derive(Debug, Clone)]
pub(crate) struct Buffer {
    pub(crate) edge_resistances: Vec<f64>,
    pub(crate) edge_resistances_prev: Vec<f64>,
    pub(crate) coefficient_values: Vec<f64>,

    pub(crate) edge_currents: Vec<f64>,
    pub(crate) edge_currents_prev: Vec<f64>,

    pub(crate) edge_voltages: Vec<f64>,
    pub(crate) edge_voltages_prev: Vec<f64>,

    // Buffers for network equation
    pub(crate) x: Vec<f64>,
    pub(crate) f_x: Vec<f64>,
    pub(crate) x_for_jac: Vec<f64>,
    pub(crate) f_x_for_jac: Vec<f64>,
    pub(crate) jac: Matrix<f64>,
    pub(crate) lu: crate::linalg::LuWorkspace,

    // Buffers for the calcution of the jacobian
    pub(crate) jac_f_x: Vec<f64>,
}

impl Buffer {
    pub(crate) fn new(edge_count: usize, network_equations: usize) -> Self {
        Self {
            edge_resistances: vec![0.0; edge_count],
            edge_resistances_prev: vec![0.0; edge_count],
            coefficient_values: vec![0.0; edge_count],
            edge_currents: vec![0.0; edge_count],
            edge_currents_prev: vec![0.0; edge_count],
            edge_voltages: vec![0.0; edge_count],
            edge_voltages_prev: vec![0.0; edge_count],
            x: vec![0.0; network_equations],
            f_x: vec![0.0; network_equations],
            x_for_jac: vec![0.0; network_equations],
            f_x_for_jac: vec![0.0; network_equations],
            jac: Matrix::repeat(network_equations, network_equations, 0.0),
            lu: crate::linalg::LuWorkspace::new(network_equations),
            jac_f_x: vec![0.0; network_equations],
        }
    }

    /**
    Copy the buffers of edge resistance, edge currents and edge voltages into
    the `_prev` buffers.
     */
    pub(crate) fn update_prev(&mut self) {
        self.edge_resistances_prev
            .as_mut_slice()
            .copy_from_slice(self.edge_resistances.as_slice());
        self.edge_currents_prev
            .as_mut_slice()
            .copy_from_slice(self.edge_currents.as_slice());
        self.edge_voltages_prev
            .as_mut_slice()
            .copy_from_slice(self.edge_voltages.as_slice());
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    #[cfg(feature = "serde")]
    use crate::AndersonConfig;

    #[test]
    fn solver_configuration_defaults_to_newton_and_adaptive_stepping() {
        let config = SolverConfig::default();
        assert!(matches!(
            config.algorithm,
            SolverAlgorithm::NewtonRaphson(_)
        ));
        assert!(matches!(
            config.source_stepping,
            SourceStepping::OnFailure(_)
        ));
        let SourceStepping::OnFailure(stepping) = config.source_stepping else {
            unreachable!();
        };
        assert_eq!(stepping.initial_step, 0.2);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn algorithm_and_source_stepping_round_trip_through_serde() {
        let config = SolverConfig {
            algorithm: SolverAlgorithm::Anderson(AndersonConfig {
                relaxation: 0.7,
                history_depth: 3,
            }),
            source_stepping: SourceStepping::Always(Default::default()),
            ..SolverConfig::default()
        };
        let encoded = serde_value::to_value(&config).unwrap();
        let decoded = SolverConfig::deserialize(encoded).unwrap();
        assert_eq!(decoded.algorithm, config.algorithm);
        assert_eq!(decoded.source_stepping, config.source_stepping);
        assert_eq!(decoded.parallelism, config.parallelism);
    }

    #[test]
    fn solver_convergence_uses_current_and_voltage_tolerances() {
        let config = SolverConfig::default();

        assert!(config.is_root(&[5e-13, 5e-7], &[0.0, 0.0], 1, 1.0));
        assert!(!config.is_root(&[5e-7, 5e-13], &[0.0, 0.0], 1, 1.0));
    }

    #[test]
    fn solver_convergence_uses_relative_tolerance() {
        let config = SolverConfig::default();

        assert!(config.is_root(&[0.5], &[1_000.0], 1, 1.0));
        assert!(!config.is_root(&[2.0], &[1_000.0], 1, 1.0));
    }

    #[test]
    fn test_network_excitation() {
        fn test_network_excitation_inner(
            first_curr: CurrentSources,
            first_volt: VoltageSources,
            second_curr: CurrentSources,
            second_volt: VoltageSources,
        ) {
            let mut mat = Matrix::repeat(3, 7, 0.0);
            mat[(0, 5)] = 1.0;
            mat[(1, 0)] = 1.0;
            let edge_types = &[
                Type::Voltage,
                Type::Resistance,
                Type::Resistance,
                Type::Resistance,
                Type::Resistance,
                Type::Current,
                Type::Resistance,
            ];
            let mut exc_calculator = NetworkExcitation::new(mat);
            {
                exc_calculator.calculate(
                    &[],
                    &[],
                    &first_curr,
                    &first_volt,
                    edge_types,
                    usize::MAX,
                );

                let edge_exc: Vec<f64> = exc_calculator.edges().as_slice().to_vec();
                assert_eq!(edge_exc, vec![-1.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0]);

                let net_exc: Vec<f64> = exc_calculator.network().as_slice().to_vec();
                assert_eq!(net_exc, vec![5.0, -1.0, 0.0]);
            }

            {
                exc_calculator.calculate(
                    &[],
                    &[],
                    &second_curr,
                    &second_volt,
                    edge_types,
                    usize::MAX,
                );

                let edge_exc: Vec<f64> = exc_calculator.edges().as_slice().to_vec();
                assert_eq!(edge_exc, vec![3.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0]);

                let net_exc: Vec<f64> = exc_calculator.network().as_slice().to_vec();
                assert_eq!(net_exc, vec![-2.0, 3.0, 0.0]);
            }
        }

        test_network_excitation_inner(
            CurrentSources::Slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0]),
            EdgeValueInputs::Slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            CurrentSources::Slice(&[0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0]),
            EdgeValueInputs::Slice(&[-3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        );

        test_network_excitation_inner(
            CurrentSources::IdxAndVals(&[(5, 5.0)]),
            EdgeValueInputs::IdxAndVals(&[(0, 1.0)]),
            CurrentSources::IdxAndVals(&[(5, -2.0)]),
            EdgeValueInputs::IdxAndVals(&[(0, -3.0)]),
        );

        let first_curr = |mut args: FunctionArgs| {
            let (_, val) = args.edge_value_and_type.iter_mut().next().unwrap();
            *val = 5.0;
        };
        let first_volt = |mut args: FunctionArgs| {
            let (_, val) = args.edge_value_and_type.iter_mut().next().unwrap();
            *val = 1.0;
        };
        let second_curr = |mut args: FunctionArgs| {
            let (_, val) = args.edge_value_and_type.iter_mut().next().unwrap();
            *val = -2.0;
        };
        let second_volt = |mut args: FunctionArgs| {
            let (_, val) = args.edge_value_and_type.iter_mut().next().unwrap();
            *val = -3.0;
        };
        test_network_excitation_inner(
            CurrentSources::Function(&first_curr),
            VoltageSources::Function(&first_volt),
            CurrentSources::Function(&second_curr),
            VoltageSources::Function(&second_volt),
        );
    }

    #[test]
    fn test_coefficient_matrix() {
        let mut coeff_mat = Matrix::repeat(3, 3, 0.0);
        coeff_mat[(0, 0)] = 1.0;

        let mut matrix = ResistanceCoupling::new(3, 3, 4, 1);
        matrix
            .entry_mut(1, 1)
            .copy_from_slice(&[0.0, 1.0, 1.0, 1.0]);
        matrix
            .entry_mut(2, 2)
            .copy_from_slice(&[1.0, 1.0, 0.0, 0.0]);
        matrix
            .entry_mut(1, 2)
            .copy_from_slice(&[-1.0, 0.0, 0.0, 0.0]);
        matrix
            .entry_mut(2, 1)
            .copy_from_slice(&[-1.0, 0.0, 0.0, 0.0]);

        let mut coefficient_matrix = CoefficientMatrix::new(coeff_mat, matrix);
        let res = coefficient_matrix
            .calculate(&[1.5, 0.5, 2.7, 0.1], ParallelismThresholds::sequential());

        approxim::assert_abs_diff_eq!(res[(0, 0)], 1.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(1, 0)], 0.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(2, 0)], 0.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(0, 1)], 0.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(1, 1)], 3.3, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(2, 1)], -1.5, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(0, 2)], 0.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(1, 2)], -1.5, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(res[(2, 2)], 2.0, epsilon = 1e-3);
    }
}
