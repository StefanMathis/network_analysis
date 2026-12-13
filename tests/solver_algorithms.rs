use network_analysis::*;

// A 2 V source across a nonlinear resistor R(i) = 1 + i² Ω and a
// 1 Ω resistor. The exact solution is (i_source, i_nonlinear,
// i_linear) = (-3, 1, 2) A: 2 = i_nonlinear + i_nonlinear³.
fn network() -> Network {
    Network::from_node_edges(&[
        NodeEdge::new(0, 1, Type::Voltage),
        NodeEdge::new(0, 1, Type::Resistance),
        NodeEdge::new(0, 1, Type::Resistance),
    ])
    .unwrap()
}

fn resistances(mut args: FunctionArgs<'_>) {
    for (index, value) in args.edge_value_and_type.iter_mut() {
        *value = if index == 1 {
            1.0 + args.edge_currents[index].powi(2)
        } else {
            1.0
        };
    }
}

fn check_solution<N: NetworkAnalysis>(algorithm: SolverAlgorithm, stepping: SourceStepping) {
    let network = network();
    let mut analysis = N::new(&network);
    let config = SolverConfig {
        algorithm,
        source_stepping: stepping,
        relative_tolerance: 1e-8,
        absolute_current_tolerance: 1e-10,
        absolute_voltage_tolerance: 1e-10,
        ..SolverConfig::default()
    };
    let solution = analysis
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap_or_else(|error| {
            panic!(
                "{:?} / {:?}: {error:?}",
                config.algorithm, config.source_stepping
            )
        });
    for (&actual, expected) in solution.currents().iter().zip([-3.0, 1.0, 2.0]) {
        approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }
    for (&actual, expected) in solution.voltages().iter().zip([2.0, 2.0, 2.0]) {
        assert!(
            (actual - expected).abs() <= 1e-8,
            "{:?} / {}: {actual} != {expected}",
            config.algorithm,
            std::any::type_name::<N>(),
        );
    }
    assert!(solution.iter_count() > 0);
}

#[test]
fn all_algorithms_agree_with_analytical_network_solution() {
    for algorithm in [
        SolverAlgorithm::Picard(PicardConfig { relaxation: 0.5 }),
        SolverAlgorithm::Anderson(AndersonConfig::default()),
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
    ] {
        check_solution::<MeshAnalysis>(algorithm.clone(), SourceStepping::Disabled);
        check_solution::<NodalAnalysis>(algorithm, SourceStepping::Disabled);
    }
}

#[test]
fn continuation_reaches_full_excitation_with_both_formulations() {
    let stepping = SourceStepping::Always(AdaptiveSourceStepping::default());
    check_solution::<MeshAnalysis>(
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
        stepping.clone(),
    );
    check_solution::<NodalAnalysis>(
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
        stepping,
    );
}

#[test]
fn function_based_excitations_are_scaled_during_continuation() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Always(AdaptiveSourceStepping::default()),
        ..SolverConfig::default()
    };
    let excitation = |mut args: FunctionArgs<'_>| {
        for (_, value) in args.edge_value_and_type.iter_mut() {
            *value = 2.0;
        }
    };
    let solution = analysis
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Function(&excitation),
            &config,
        )
        .unwrap();
    approxim::assert_abs_diff_eq!(solution.currents()[1], 1.0, epsilon = 1e-3);
    approxim::assert_abs_diff_eq!(solution.voltages()[0], 2.0, epsilon = 1e-12);
}

#[test]
fn augmented_nodal_analytic_and_numerical_jacobians_agree() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Disabled,
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    let numerical = analysis
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap()
        .currents()
        .to_vec();

    let mut calls = 0;
    let mut jacobian = |mut output: MatrixViewMut<'_>, state: State<'_>| {
        calls += 1;
        assert_eq!(state.analysis_method(), AnalysisMethod::Nodal);
        assert_eq!(state.unknowns().len(), 4);
        assert_eq!(output.shape(), (4, 4));
        for col in 0..4 {
            for row in 0..4 {
                output[(row, col)] = state.coefficient_matrix()[(row, col)];
            }
        }
        // Resistor currents follow node potentials and voltage-source
        // currents. The first resistor's voltage law is V = i + i³.
        output[(2, 2)] += 2.0 * state.edge_currents()[1].powi(2);
    };
    let analytical = analysis
        .with_custom_jacobian(&mut jacobian)
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap()
        .currents()
        .to_vec();
    assert!(calls > 0);
    for (actual, expected) in analytical.iter().zip(numerical) {
        approxim::assert_abs_diff_eq!(*actual, expected, epsilon = 1e-8);
    }
}

fn voltage_dependent(mut args: FunctionArgs<'_>) {
    for (edge, resistance) in args.edge_value_and_type.iter_mut() {
        *resistance = if edge == 1 {
            1.0 + args.edge_voltages[edge].powi(2)
        } else {
            1.0
        };
    }
}

#[test]
fn voltage_dependent_resistance_uses_consistent_mesh_trial_voltages() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    for algorithm in [
        SolverAlgorithm::Picard(PicardConfig::default()),
        SolverAlgorithm::Anderson(AndersonConfig::default()),
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
    ] {
        let config = SolverConfig {
            algorithm,
            source_stepping: SourceStepping::Disabled,
            relative_tolerance: 1e-9,
            ..SolverConfig::default()
        };
        let solution = analysis
            .solve(
                Resistances::Function(&voltage_dependent),
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        // The source fixes both resistor voltages at 2 V; R(2 V) = 5 Ω.
        for (&actual, expected) in solution.currents().iter().zip([-2.4, 0.4, 2.0]) {
            approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
        }
        approxim::assert_abs_diff_eq!(solution.resistances()[1], 5.0, epsilon = 1e-8);
        for &voltage in solution.voltages() {
            approxim::assert_abs_diff_eq!(voltage, 2.0, epsilon = 1e-8);
        }
    }
}

#[test]
fn voltage_dependent_resistance_with_current_source_matches_both_formulations() {
    fn solve<N: NetworkAnalysis>() {
        let network = Network::from_node_edges(&[
            NodeEdge::new(0, 1, Type::Current),
            NodeEdge::new(0, 1, Type::Resistance),
            NodeEdge::new(0, 1, Type::Resistance),
        ])
        .unwrap();
        let mut analysis = N::new(&network);
        let config = SolverConfig {
            source_stepping: SourceStepping::Always(Default::default()),
            relative_tolerance: 1e-9,
            absolute_voltage_tolerance: 1e-10,
            ..SolverConfig::default()
        };
        let solution = analysis
            .solve(
                Resistances::Function(&voltage_dependent),
                CurrentSources::Slice(&[1.5, 0.0, 0.0]),
                VoltageSources::none(),
                &config,
            )
            .unwrap();
        // At -1 V, the nonlinear edge has 2 Ω and carries -0.5 A;
        // the 1 Ω edge carries -1 A. Both cancel the 1.5 A source.
        for (&actual, expected) in solution.currents().iter().zip([1.5, -0.5, -1.0]) {
            approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
        }
        for &voltage in solution.voltages() {
            approxim::assert_abs_diff_eq!(voltage, -1.0, epsilon = 1e-8);
        }
    }
    solve::<MeshAnalysis>();
    solve::<NodalAnalysis>();
}

#[test]
fn augmented_mesh_analytic_and_numerical_jacobians_agree() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Disabled,
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    let numerical = analysis
        .solve(
            Resistances::Function(&voltage_dependent),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap()
        .currents()
        .to_vec();
    let mut calls = 0;
    let mut jacobian = |mut output: MatrixViewMut<'_>, state: State<'_>| {
        calls += 1;
        assert_eq!(state.analysis_method(), AnalysisMethod::Mesh);
        assert_eq!(state.unknowns().len(), 4);
        assert_eq!(output.shape(), (4, 4));
        for col in 0..4 {
            for row in 0..4 {
                output[(row, col)] = state.coefficient_matrix()[(row, col)];
            }
        }
        // The first resistor law is v - (1 + v²)i = 0.
        output[(2, 2)] -= 2.0 * state.edge_voltages()[1] * state.edge_currents()[1];
    };
    let analytical = analysis
        .with_custom_jacobian(&mut jacobian)
        .solve(
            Resistances::Function(&voltage_dependent),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap()
        .currents()
        .to_vec();
    assert!(calls > 0);
    for (actual, expected) in analytical.iter().zip(numerical) {
        approxim::assert_abs_diff_eq!(*actual, expected, epsilon = 1e-8);
    }
}

#[test]
fn mesh_reuses_both_linear_and_augmented_systems() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig::default();
    for dynamic in [true, false, true] {
        let values = [0.0, 5.0, 1.0];
        let input = if dynamic {
            Resistances::Function(&voltage_dependent)
        } else {
            Resistances::Slice(&values)
        };
        let solution = analysis
            .solve(
                input,
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        approxim::assert_abs_diff_eq!(solution.currents()[1], 0.4, epsilon = 1e-8);
        if !dynamic {
            assert_eq!(solution.iter_count(), 0);
        }
    }
}

#[test]
fn nodal_reuses_both_linear_and_augmented_systems() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let config = SolverConfig::default();
    for dynamic in [true, false, true] {
        let values = [0.0, 2.0, 1.0];
        let input = if dynamic {
            Resistances::Function(&resistances)
        } else {
            Resistances::Slice(&values)
        };
        let result = analysis
            .solve(
                input,
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        approxim::assert_abs_diff_eq!(result.currents()[1], 1.0, epsilon = 1e-3);
        approxim::assert_abs_diff_eq!(result.currents()[2], 2.0, epsilon = 1e-3);
        if !dynamic {
            assert_eq!(result.iter_count(), 0);
        }
    }
}

#[test]
fn coupled_resistance_laws_share_the_same_trial_currents() {
    fn coupled(mut args: FunctionArgs<'_>) {
        let currents = args.edge_currents;
        for (index, resistance) in args.edge_value_and_type.iter_mut() {
            *resistance = if index == 1 {
                1.0 + currents[2].powi(2)
            } else {
                1.0 + currents[1].powi(2)
            };
        }
    }
    fn solve<N: NetworkAnalysis>() {
        let network = network();
        let mut analysis = N::new(&network);
        let config = SolverConfig {
            source_stepping: SourceStepping::Disabled,
            relative_tolerance: 1e-9,
            ..SolverConfig::default()
        };
        let solution = analysis
            .solve(
                Resistances::Function(&coupled),
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        // Independently: both resistors carry 1 A, each has 2 Ω, and
        // Kirchhoff's current law gives -2 A through the source.
        for (actual, expected) in solution.currents().iter().zip([-2.0, 1.0, 1.0]) {
            approxim::assert_abs_diff_eq!(*actual, expected, epsilon = 1e-6);
        }
    }
    solve::<MeshAnalysis>();
    solve::<NodalAnalysis>();
}

#[test]
fn rejects_incompatible_jacobian_and_invalid_settings() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let config = SolverConfig {
        algorithm: SolverAlgorithm::Picard(PicardConfig::default()),
        ..SolverConfig::default()
    };
    let mut jacobian = |mut output: MatrixViewMut<'_>, _: State<'_>| output.fill(0.0);
    let error = analysis.with_custom_jacobian(&mut jacobian).solve(
        Resistances::Function(&resistances),
        CurrentSources::none(),
        VoltageSources::Slice(&[2.0, 0.0, 0.0]),
        &config,
    );
    assert!(matches!(error, Err(SolveError::CustomJacobianUnsupported)));

    let invalid = SolverConfig {
        relative_tolerance: -1.0,
        ..SolverConfig::default()
    };
    assert!(matches!(
        analysis.solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &invalid,
        ),
        Err(SolveError::InvalidSolverConfig)
    ));
}

#[test]
fn validates_initial_slices_before_nonlinear_solving() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let error = analysis
        .with_initial_values(&[1.0], &[0.0, 0.0, 0.0])
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &SolverConfig::default(),
        );
    assert!(matches!(error, Err(SolveError::SliceWrongLength { .. })));
}

#[test]
fn invalid_component_values_do_not_report_a_solution() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let nan_resistance = |mut args: FunctionArgs<'_>| {
        for (_, value) in args.edge_value_and_type.iter_mut() {
            *value = f64::NAN;
        }
    };
    let result = analysis.solve(
        Resistances::Function(&nan_resistance),
        CurrentSources::none(),
        VoltageSources::Slice(&[2.0, 0.0, 0.0]),
        &SolverConfig::default(),
    );
    assert!(matches!(result, Err(SolveError::NonFiniteEvaluation)));
}

#[test]
fn source_stepping_recovers_after_a_failed_full_excitation_attempt() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let observations = std::cell::RefCell::new(Vec::new());
    let varying_resistance = |args: FunctionArgs<'_>| {
        observations.borrow_mut().push(args.edge_voltages[0]);
        resistances(args);
    };
    let direct = SolverConfig {
        source_stepping: SourceStepping::Disabled,
        maxiter: 4,
        relative_tolerance: 1e-6,
        ..SolverConfig::default()
    };
    let inputs = (
        Resistances::Function(&varying_resistance),
        CurrentSources::none(),
        VoltageSources::Slice(&[2.0, 0.0, 0.0]),
    );
    assert!(
        analysis
            .solve(inputs.0, inputs.1, inputs.2, &direct)
            .is_err()
    );

    let with_retries = SolverConfig {
        source_stepping: SourceStepping::OnFailure(Default::default()),
        ..direct
    };
    let solution = analysis
        .solve(inputs.0, inputs.1, inputs.2, &with_retries)
        .unwrap();
    approxim::assert_abs_diff_eq!(solution.currents()[1], 1.0, epsilon = 1e-4);
    assert!(
        observations
            .borrow()
            .iter()
            .any(|&voltage| voltage > 0.0 && voltage < 1.0)
    );
}

#[test]
fn repeated_anderson_solves_start_with_fresh_history() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        algorithm: SolverAlgorithm::Anderson(AndersonConfig::default()),
        source_stepping: SourceStepping::Disabled,
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    for _ in 0..3 {
        let solution = analysis
            .solve(
                Resistances::Function(&resistances),
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        for (&actual, expected) in solution.currents().iter().zip([-3.0, 1.0, 2.0]) {
            approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
        }
    }
}

#[test]
fn switching_algorithms_between_solves_is_consistent() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    for algorithm in [
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
        SolverAlgorithm::Picard(PicardConfig { relaxation: 0.5 }),
        SolverAlgorithm::Anderson(AndersonConfig::default()),
        SolverAlgorithm::NewtonRaphson(NewtonRaphsonConfig::default()),
    ] {
        let config = SolverConfig {
            algorithm,
            source_stepping: SourceStepping::Disabled,
            relative_tolerance: 1e-9,
            ..SolverConfig::default()
        };
        let solution = analysis
            .solve(
                Resistances::Function(&resistances),
                CurrentSources::none(),
                VoltageSources::Slice(&[2.0, 0.0, 0.0]),
                &config,
            )
            .unwrap();
        for (&actual, expected) in solution.currents().iter().zip([-3.0, 1.0, 2.0]) {
            approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
        }
    }
}

#[test]
fn anderson_acceleration_combines_with_source_stepping() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        algorithm: SolverAlgorithm::Anderson(AndersonConfig::default()),
        source_stepping: SourceStepping::Always(AdaptiveSourceStepping {
            initial_step: 0.25,
            ..AdaptiveSourceStepping::default()
        }),
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    let solution = analysis
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap();
    for (&actual, expected) in solution.currents().iter().zip([-3.0, 1.0, 2.0]) {
        approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }
}

#[test]
fn custom_jacobian_is_used_across_source_steps() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Always(AdaptiveSourceStepping {
            initial_step: 0.25,
            ..AdaptiveSourceStepping::default()
        }),
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    let calls = std::cell::Cell::new(0);
    let mut jacobian = |mut output: MatrixViewMut<'_>, state: State<'_>| {
        calls.set(calls.get() + 1);
        for col in 0..4 {
            for row in 0..4 {
                output[(row, col)] = state.coefficient_matrix()[(row, col)];
            }
        }
        // The first resistor law is v - (1 + v²)i = 0.
        output[(2, 2)] -= 2.0 * state.edge_voltages()[1] * state.edge_currents()[1];
    };
    let solution = analysis
        .with_custom_jacobian(&mut jacobian)
        .solve(
            Resistances::Function(&voltage_dependent),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap();
    assert!(calls.get() > 1);
    for (&actual, expected) in solution.currents().iter().zip([-2.4, 0.4, 2.0]) {
        approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }
}

#[test]
fn state_previous_values_match_the_last_accepted_iteration() {
    let network = network();
    let mut analysis = NodalAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Disabled,
        relative_tolerance: 1e-9,
        ..SolverConfig::default()
    };
    let mut snapshots = Vec::new();
    let mut jacobian = |mut output: MatrixViewMut<'_>, state: State<'_>| {
        snapshots.push([
            state.edge_currents().to_vec(),
            state.edge_currents_prev().to_vec(),
            state.edge_voltages().to_vec(),
            state.edge_voltages_prev().to_vec(),
            state.edge_resistances().to_vec(),
            state.edge_resistances_prev().to_vec(),
        ]);
        for col in 0..4 {
            for row in 0..4 {
                output[(row, col)] = state.coefficient_matrix()[(row, col)];
            }
        }
        // The first resistor law is V = i + i³.
        output[(2, 2)] += 2.0 * state.edge_currents()[1].powi(2);
    };
    analysis
        .with_custom_jacobian(&mut jacobian)
        .solve(
            Resistances::Function(&resistances),
            CurrentSources::none(),
            VoltageSources::Slice(&[2.0, 0.0, 0.0]),
            &config,
        )
        .unwrap();
    assert!(snapshots.len() > 1);
    for pair in snapshots.windows(2) {
        let (previous, current) = (&pair[0], &pair[1]);
        assert_eq!(current[1], previous[0]);
        assert_eq!(current[3], previous[2]);
        assert_eq!(current[5], previous[4]);
    }
}

#[test]
fn iteration_limit_is_checked_before_another_correction() {
    let network = network();
    let mut analysis = MeshAnalysis::new(&network);
    let config = SolverConfig {
        source_stepping: SourceStepping::Disabled,
        maxiter: 1,
        ..SolverConfig::default()
    };
    let result = analysis.solve(
        Resistances::Function(&resistances),
        CurrentSources::none(),
        VoltageSources::Slice(&[2.0, 0.0, 0.0]),
        &config,
    );
    assert!(matches!(result, Err(SolveError::MaxIterReached(1))));
}
