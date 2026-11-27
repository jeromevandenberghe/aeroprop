# AeroProp

AeroProp is an open-source Python framework for coupled aerodynamic
and propulsion simulations.

## Features

- Interfaces to the following aerodynamic solvers: SDPM, BLASTER
- Interfaces to the BEMT propulsion solver
- Aerodynamics propulsion coupling (one way for now)
- Support for distributed propulsion configurations

## Architecture

The framework is organized into three main modules:

- `aero`: Interfaces to aerodynamic solvers.
- `propulsion`: Interfaces to propulsion solvers.
- `coupling`: Aerodynamics propulsion coupling algorithms.
- `polars`: Interfaces to compute the polars based on Neuralfoil and output files of Xfoil.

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