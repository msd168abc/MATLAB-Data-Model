# MATLAB-Data-Model

A comprehensive MATLAB repository of optimization algorithms, machine learning regressors, and deep learning architectures tailored for **textile engineering (spinning processes)**. This project focuses on **automatic cotton blending**, **spinning process parameter inversion**, and **yarn quality prediction**.

---

## 📂 Repository Structure

```text
MATLAB-Data-Model/
├── 1. Automatic cotton blending/                # Optimization frameworks for raw material allocation
│   ├── peimian_GA/                              # Single-objective Genetic Algorithm (GA)
│   ├── peimian_NSGAII/                          # Multi-objective NSGA-II optimization
│   ├── peimian_PSO_GSO/                         # Hybrid Particle Swarm & Glowworm Swarm Optimization
│   └── peimian_yuan/                            # Baseline datasets & reference scripts
│
├── 2. Inversion of spinning process parameters/ # Parameter inversion via deep learning
│   ├── CNN_BP/                                  # CNN feature extraction + BP neural network
│   ├── CNN_LSTM_IGA/                            # CNN-LSTM optimized by Improved Genetic Algorithm (IGA)
│   ├── LSTM/                                    # Standard Long Short-Term Memory network
│   ├── Multiout_CNN_LSTM_IGA/                   # Multi-output CNN-LSTM with IGA optimization
│   └── Multiprocess_LSTM/                       # Multi-process LSTM framework for sequential stages
│
└── 3. Yarn quality prediction/                  # Machine learning regressors & visualization
    ├── mixed_kernel_SVR/                        # SVR with custom mixed/hybrid kernel functions
    ├── Multi_kernel_SVR/                        # Multiple Kernel Learning (MKL) for SVR
    ├── PSO_GA_BP/                               # BP Neural Network optimized via PSO and GA
    ├── PSO_SVR/                                 # SVR hyperparameter optimization via PSO
    ├── Research_Drawing.m                       # Main data visualization & plotting routine
    └── spider_plot.m                            # Custom radar/spider chart generation script
```

---

## 🚀 Core Research Modules

### 1️⃣ Automatic Cotton Blending
Automates the cotton blending (*peimian*) process using meta-heuristic optimization to balance fiber properties (such as fiber length, micronaire, and strength) while minimizing raw material costs.
* **GA & NSGA-II**: Single- and multi-objective evolutionary strategies for selecting optimal cotton bale combinations from inventory.
* **PSO-GSO**: Combines Particle Swarm Optimization with Glowworm Swarm Optimization to escape local optima under non-linear blending constraints.

### 2️⃣ Inversion of Spinning Process Parameters
Reverses the spinning pipeline by taking target yarn specifications and inferring the required process parameters (e.g., draft ratios, spindle speeds, and traveler weights).
* **CNN-LSTM-IGA & Multi-Output Architectures**: Combines CNNs for spatial pattern extraction with LSTMs for sequential drafting-zone modeling, fine-tuned via an Improved Genetic Algorithm (IGA) to predict multiple process variables simultaneously.
* **Baseline & Parallel Models**: Includes `CNN_BP`, standard `LSTM`, and `Multiprocess_LSTM` frameworks for cross-architecture benchmarking.

### 3️⃣ Yarn Quality Prediction
Predicts key mechanical and physical yarn metrics (e.g., breaking tenacity, evenness CV%, and hairiness) from raw fiber properties and spinning parameters.
* **Kernel & Swarm-Optimized Regressors**: Covers `Multi_kernel_SVR` (MKL-SVR), `mixed_kernel_SVR`, `PSO_SVR`, and `PSO_GA_BP` to handle highly non-linear, heterogeneous textile data.
* **Visualization Tools**: Provides `Research_Drawing.m` and `spider_plot.m` to generate radar charts comparing predicted metrics against experimental baselines.

---

## 🛠️ Requirements & Quick Start

### Environment
* **MATLAB**: R2021a or newer recommended.
* **Required Toolboxes**:
  * Global Optimization Toolbox
  * Statistics and Machine Learning Toolbox
  * Deep Learning Toolbox

### Quick Start
1. Open MATLAB and navigate to the target module directory:
   ```matlab
   cd('1. Automatic cotton blending/peimian_NSGAII')
   ```
2. Run the main entry script in that folder to execute the optimization or training pipeline (e.g., viewing the Pareto front or prediction metrics).
3. To reproduce the visualization figures, run:
   ```matlab
   run('3. Yarn quality prediction/Research_Drawing.m')
   ```

---

## 🤝 Contributing & Citation

Contributions that improve model robustness, add new optimization strategies, or expand benchmark datasets are welcome. Feel free to open an issue or submit a pull request.

If you find this repository helpful in your research, please consider citing it:

```bibtex
@misc{matlab_data_model,
  title  = {MATLAB-Data-Model: Optimization and Deep Learning Models for Textile Spinning},
  author = {Your Name},
  year   = {2026},
  url    = {https://github.com/msd168abc/MATLAB-Data-Model}
}
```

## 📄 License

This project is released under the [MIT License](LICENSE).
