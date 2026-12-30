# NN Human & Car Sim (C++ / 3D)

![C++14](https://img.shields.io/badge/C%2B%2B-14-00599C?style=flat-square&logo=cplusplus)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?style=flat-square&logo=cmake)
![raylib](https://img.shields.io/badge/raylib-5.0-red?style=flat-square)
![Neuroevolution](https://img.shields.io/badge/AI-Neuroevolution%20%2B%20GA-brightgreen?style=flat-square)

**NN Human & Car Sim** is a high-performance C++14 neuroevolution sandbox that trains autonomous agents from scratch using a custom feedforward neural network (`NeuralNetwork`) and genetic algorithm (`GeneticTrainer`), paired with a real-time 3D `raylib` visualizer (`WorldRenderer`).

The project features two distinct physics-driven environments sharing the same evolution engine—a **13-node 3D XPBD Ragdoll Human Walker** learning upright locomotion and waypoint navigation, and an **Autonomous City Car Traffic Simulation** learning lane keeping, collision avoidance, and traffic-light compliance—alongside a **live Neural Network Visualizer** that renders every layer and decision in real time.

### Key Highlights
- **3D XPBD Ragdoll Human (`HumanWorldSim`)**: 13-node / 12-bone pure ragdoll with anatomical joint limits, heel-toe ground traction, and neuromuscular activation lag (`28 -> 24 -> 16 -> 9`).
- **Autonomous Car Traffic (`TrafficSim`)**: Multi-intersection city road grid with dynamic traffic lights, buildings, and 7-beam raycast perception (`15 -> 16 -> 12 -> 2`).
- **Live Neural Network Visualizer**: Automatically opens in 3D `--train` mode (or toggle anytime with `V`), displaying the input layer, all hidden layers, glowing synaptic signal pathways, and labeled decision meters.
- **Dual Execution Modes**: Run high-speed headless evolution via `train_runner` or inspect, guide, and train agents interactively in 3D via `world_runner`.

---

## Project Structure
- `src/nn/` — Pure C++ feedforward Neural Network (`NeuralNetwork`) and Genetic Algorithm trainer (`GeneticTrainer`).
- `src/sim/` — Headless simulation core:
  - **Humans**: `Human` (13-node 3D XPBD pure ragdoll with body-frame muscles & anatomical joint limits) and `HumanWorldSim`.
  - **Cars**: `RoadNetwork`, `Car`, and `TrafficSim` with raycast sensors and traffic lights.
- `src/render/` — 3D `raylib` renderer (`WorldRenderer`).
- `src/apps/train_main.cpp` — **`train_runner`**: Headless, high-speed NN training executable.
- `src/apps/world_main.cpp` — **`world_runner`**: Interactive 3D training & testing world executable.

---

## Build (Release)
```powershell
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

---

## Human Ragdoll Simulation (`--humans`)

> Default mode when neither `--cars` nor `--humans` is specified.

### 1. Headless Training (`train_runner.exe`)
Start a fresh training run:
```powershell
.\build\train_runner.exe --generations 150 --population 80 --humans 2 --steps 600 --output weights/human_best.nn
```
Resume training from an existing checkpoint:
```powershell
.\build\train_runner.exe --resume weights/human_best.nn --generations 150 --population 80 --humans 2 --steps 720 --output weights/human_best.nn
```
Options for `train_runner.exe`:
- `--mode car|human` — Simulation mode (default: `human`; `--cars` selects `car`, `--humans` selects `human`)
- `--generations N` — Number of generations (default: `100`)
- `--population N` — Population size (default: `60`)
- `--steps N` — Simulation steps per episode at 60Hz (default: `720`)
- `--humans N` — Humans per simulation episode (default: `8`)
- `--cars N` — Cars per simulation episode (selects car mode, default: `10`)
- `--waypoint X Z` — Fixed target waypoint
- `--resume PATH` — Continue training from an existing `.nn` weights file
- `--output PATH` — Output weights file (default: `weights/human_best.nn` or `weights/best_brain.nn` in car mode)
- `--seed N` — Random seed (default: `42`)

### 2. Open 3D Training World (`world_runner.exe --train`)
```powershell
.\build\world_runner.exe --train --humans 4 --population 30 --weights weights/human_best.nn
```
*(Left-click on the ground to move the training waypoint; press `8` for 8x speed.)*

### 3. Open 3D Testing World (`world_runner.exe`)
```powershell
.\build\world_runner.exe --weights weights/human_best.nn --humans 4
```

---

## Car Traffic Simulation (`--cars`)

> Pass `--cars N` (or `--mode car`) to run `TrafficSim` with `15 -> 16 -> 12 -> 2` weights (`weights/best_brain.nn` by default).

### 1. Headless Training
```powershell
.\build\train_runner.exe --generations 80 --population 50 --cars 10 --steps 600 --output weights/best_brain.nn
```
Resume training:
```powershell
.\build\train_runner.exe --resume weights/best_brain.nn --generations 80 --population 50 --cars 10 --steps 600 --output weights/best_brain.nn
```

### 2. Open 3D Training World
```powershell
.\build\world_runner.exe --train --cars 4
```

### 3. Open 3D Testing World
```powershell
.\build\world_runner.exe --weights weights/best_brain.nn --cars 12
```

Options for `world_runner.exe`:
- `--mode car|human` — Simulation mode (default: `human`; `--cars` selects `car`, `--humans` selects `human`)
- `--cars N` — Number of cars to spawn (selects car mode; default: `12` in test, `4` in `--train`)
- `--humans N` — Number of humans to spawn (selects human mode; default: `8` in test, `4` in `--train`)
- `--weights PATH` — Weights file to load (default: `weights/human_best.nn` or `weights/best_brain.nn` in car mode)
- `--train` — Enable live 3D GA training mode
- `--population N` — Population size in `--train` mode (default: `30`)
- `--seed N` — Random seed (default: `2026`)

---

## 3D World Controls (`world_runner.exe`)
- **Left-Click on Human/Car** (or **TAB**): Select & follow a specific agent
- **Left-Click on Ground/Road**: Set waypoint for the selected agent (or all agents if none selected; sets training waypoint in `--train` mode)
- **C**: Clear waypoint
- **V**: Toggle Live Neural Network Visualization (auto-enabled in `--train` mode)
- **Right-Click + Drag**: Orbit camera
- **WASD**: Pan camera
- **Mouse Wheel**: Zoom
- **SPACE**: Pause / Resume
- **0 / 1 / 2 / 4 / 8**: Simulation speed (`0.25x`, `1x`, `2x`, `4x`, and `8x` in `--train`)
- **N**: Spawn an extra agent (test mode)
- **R**: Reset world (test mode)
