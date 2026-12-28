# CausalIQ Discovery - Development Roadmap

**Last updated**: December 28, 2026

This project roadmap fits into the [overall ecosystem roadmap](https:/https://causaliq.org/projects/ecosystem_roadmap/)

## 🚧 Under Development

### Release v0.1.0 Foundation Algorithms [January 2027]

Support for all algorithms listed in [algorithms.md](./userguide/algorithms.md) without
knowledge guidance with the following commit sequence:

1. ✅ `learn_graph` signature, parameter validation, and algorithm framework
1. ✅ `DiscoveryResult` model and output serialisation
1. ✅ Data input handling
1. ✅ `tabu-stable` algorithm
1. ✅ Score-based execution trace
1. ✅ `hc-stable` algorithm
1. ✅ `BnlearnAdapter` package adapter
1. ✅ bnlearn `hc` and `tabu`
1. ✅ bnlearn constraint-based: `pc-stable`, `gs`, `iiamb`
1. ✅ bnlearn hybrid: `h2pc`, `mmhc`
1. ✅ `variant` parameter and CLI completion
1. ✅ Closed-loop equivalence testing
1. ✅ `learn_graph` workflow action
1. ✅ Tetrad FGES Java integration and reference testing
1. ✅ Handle errors gracefully, categorising them systematically
1. ✅ `learn_graph` workflow action writes the trace to a separate typed workflow cache
1. ✅ Version 2 metadata envelope in workflow `_meta.json` exports
1. ✅ Optimise data loading
1. ✅ Data ordering and randomisation
1. ✅ Add timeout parameter
1. ✅ Standardise and consolidate metadata
1. ✅ Investigate poor performance
1. ✅ Refactor large modules e.g. `workflow_action`, remove code from init.py1.
1. ✅ Support Python 3.10-14, with 3.12 as default
1. ✅ Adopt SPEC 0 minimum dependency versions and badge
1. 🚧 [Investigate native R crashes](current_task.md)
1. 🛣️ `learn_graph` should report correct graph type, and initial and final score.
---

## ✅ Previous Releases

*See Git commit history for detailed implementation progress*

- none


## 🛣️ Upcoming Releases

- **Release v0.2.0 Knowledge**: Structure learning guided by required and
  forbidden arc constraints from the CausalIQ Knowledge package

- **Release v0.3.0 More Algorithms**: Expand to additional algorithm classes
  (continuous optimisation, neural network-based, exact score-based, interventional data, and time-based)

