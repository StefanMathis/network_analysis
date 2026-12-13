use network_analysis::*;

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
    use serde::Deserialize;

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
