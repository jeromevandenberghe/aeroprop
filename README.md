# AeroProp

AeroProp is an open-source Python framework for coupled aerodynamic
and propulsion simulations.

## Features

- Interfaces to the following aerodynamic solvers: SDPM, BLASTER, Lifting Line theory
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

The following instructions are intended for Linux (Ubuntu).

### 1. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/jeromevandenberghe/aeroprop.git
cd aeroprop
```

### 2. Create a virtual environment

Create a Python virtual environment to isolate the project's dependencies:

```bash
python3 -m venv aeroprop_env
```

Activate the environment:

```bash
source aeroprop_env/bin/activate
```

Once activated, `(aeroprop_env)` should appear at the beginning of your terminal prompt.

If the `venv` module is not installed, run:

```bash
sudo apt install python3-venv
```

### 3. Install the dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

### 4. Install AeroProp

Install AeroProp in editable mode:

```bash
python -m pip install -e .
```

Editable mode allows modifications to the Python source code without reinstalling the package.

## External Solvers

AeroProp supports several external aerodynamic and propulsion solvers. These are not included in `requirements.txt` and must be installed separately when needed.