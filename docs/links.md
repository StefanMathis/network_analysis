network_analysis
================

<!-- This file has ben generated with build.rs by concatenating docs/links.md,
docs/main.md and (if available docs/end.md). Do not modify this file, instead
modify the components. -->

[`Network`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/network/struct.Network.html
[`EdgeListEdge`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/network/struct.EdgeListEdge.html
[`NodeEdge`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/network/struct.NodeEdge.html
[`new`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/trait.NetworkAnalysis.html#tymethod.new
[`solve`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/trait.NetworkAnalysis.html#tymethod.solve
[`MeshAnalysis`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/mesh_analysis/struct.MeshAnalysis.html
[`NodalAnalysis`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/nodal_analysis/struct.NodalAnalysis.html
[`CurrentSources`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/type.CurrentSources.html
[`VoltageSources`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/type.VoltageSources.html
[`Resistances`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/type.Resistances.html
[`State`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/struct.State.html
[`Solution`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/struct.Solution.html
[`SolverConfig`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/struct.SolverConfig.html
[`SolverAlgorithm`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/enum.SolverAlgorithm.html
[`SourceStepping`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/enum.SourceStepping.html
[`SolveBuilder`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/shared/struct.SolveBuilder.html
[`Type`]: https://docs.rs/network_analysis/{{VERSION}}/network_analysis/network/enum.Type.html
[graph_terminology.svg]: https://raw.githubusercontent.com/StefanMathis/network_analysis/refs/heads/main/docs/img/graph_terminology.svg
[example.svg]: https://raw.githubusercontent.com/StefanMathis/network_analysis/refs/heads/main/docs/img/example.svg

[![Documentation](https://docs.rs/network_analysis/badge.svg)](https://docs.rs/network_analysis)
[![CI](https://github.com/StefanMathis/network_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/StefanMathis/network_analysis/actions/workflows/ci.yml)

A solver for linear and nonlinear networks based on the mesh and nodal analysis
methods.

The full API documentation is available at <https://docs.rs/network_analysis/{{VERSION}}/network_analysis>.

