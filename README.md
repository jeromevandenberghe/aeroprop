# AeroProp

AeroProp is an open-source Python framework for coupled aerodynamic
and propulsion simulations.

## Features

- Modular architecture
- Interfaces to aerodynamic solvers
- Interfaces to propulsion solvers
- Aerodynamics-propulsion coupling
- Support for distributed propulsion configurations

## Architecture

The framework is organized into three main modules:

- `aero`: Interfaces to aerodynamic solvers.
- `propulsion`: Interfaces to propulsion solvers.
- `coupling`: Aerodynamics-propulsion coupling algorithms.

## Installation

Clone the repository:

```bash
git clone https://github.com/jeromevandenberghe/aeroprop.git
cd aeroprop
```

Install AeroProp:

```bash
pip install -e .
```

## Dependencies

AeroProp supports external aerodynamic and propulsion solvers,
which can be installed independently.

## License

MIT License.