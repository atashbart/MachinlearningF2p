# A Comparative Study of Machine-Learning Models for the Proton Structure Function \(F_2(x,Q^2)\) Using BCDMS Data

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Field-Machine%20Learning-orange.svg)]()
[![Physics](https://img.shields.io/badge/Physics-QCD%20%7C%20DIS-purple.svg)]()

## Authors

**Elham Astaraki**<sup>1</sup>,**Fatemeh Arbabifar** <sup>2</sup>, **Shahin Atashbar Tehrani**<sup>3</sup>

<sup>1</sup> Department of Physics, Razi University, Kermanshah 67149, Iran.

<sup>2</sup> Department of Physics Education, Farhangian University, P.O. Box 14665-889, Tehran, Iran.

<sup>3</sup> Department of Physics, Faculty of Nano and Bio Science and Technology, Persian Gulf University, 75169 Bushehr, Iran.


**Corresponding Author:** Elham Astaraki

**Email:** astaraki.elham@razi.ac.ir

---

## Overview

This repository contains the Python implementations and numerical results of a comparative study investigating the performance of different machine-learning algorithms in describing the proton structure function \(F_2(x,Q^2)\) using experimental data from the BCDMS Deep Inelastic Scattering (DIS) experiment.

The primary objective is to examine the predictive capabilities, generalization performance, and statistical reliability of different machine-learning architectures in reconstructing the proton structure function over the available kinematic region.

Four machine-learning approaches are investigated:

1. **Gaussian Process Regression (GPR)**
2. **Gradient Boosting Regression (GBoost)**
3. **Multi-Layer Perceptron (MLP)**
4. **Support Vector Regression (SVR)**

The models are trained and evaluated using a consistent data-analysis framework, allowing a comparative investigation of their performance on an independent test dataset.

## Scientific Motivation

The proton structure function \(F_2(x,Q^2)\) is one of the fundamental observables in Deep Inelastic Scattering and provides essential information about the partonic structure of the proton.

Its dependence on Bjorken \(x\) and the squared four-momentum transfer \(Q^2\) reflects the underlying QCD dynamics and the scaling violations associated with the evolution of parton distribution functions.

Traditional approaches to describing the proton structure function rely on perturbative QCD and the evolution equations governing parton distributions.

Machine-learning methods offer complementary data-driven approaches capable of modeling nonlinear dependencies and reconstructing complex relationships between DIS kinematic variables and experimental observables.

In this work, four different regression algorithms are systematically investigated to assess their ability to reproduce the measured proton structure function and its kinematic dependence.

## Experimental Dataset

The analysis is based on experimental measurements of the proton structure function from the BCDMS experiment.

The dataset contains:

- **Total number of experimental data points:** 351
- **Independent test subset:** 71 data points
- **Training subset:** 280 data points

The independent test subset is kept separate from model training and is used to assess the predictive performance and generalization capability of the investigated algorithms.

Experimental statistical and systematic uncertainties are incorporated into the analysis.

The inverse-variance weighting scheme is defined as

\[
w_i=\frac{1}{\sigma_{i,\mathrm{tot}}^2},
\]

where \(\sigma_{i,\mathrm{tot}}\) denotes the total experimental uncertainty.

The kinematic variables \(x\) and \(Q^2\) are used as model inputs, while the measured structure function \(F_2(x,Q^2)\) is the prediction target.

## Machine-Learning Framework

### 1. Gaussian Process Regression (GPR)

Gaussian Process Regression is employed as a probabilistic regression approach to reconstruct the proton structure function.

The method provides predictions together with an estimate of predictive uncertainty, making it particularly useful for investigating the behavior of the reconstructed function across the DIS kinematic domain.

An ensemble-based implementation is used to investigate the stability of predictions.

### 2. Gradient Boosting Regression (GBoost)

Gradient Boosting is implemented as an ensemble learning method based on sequentially trained decision trees.

The algorithm captures nonlinear relationships between the input kinematic variables and the proton structure function.

Experimental uncertainty information is incorporated through weighted model training.

### 3. Multi-Layer Perceptron (MLP)

A Multi-Layer Perceptron neural network is employed to investigate the nonlinear mapping between the DIS kinematic variables and the measured structure function.

The implementation provides an alternative neural-network-based approach for reconstructing \(F_2(x,Q^2)\) and examining its predictive performance.

### 4. Support Vector Regression (SVR)

Support Vector Regression with a nonlinear kernel is used to model the dependence of the proton structure function on the input variables.

An ensemble-based strategy is employed to examine prediction stability and improve the robustness of the numerical reconstruction.

## Training and Validation Strategy

All models are evaluated using a common training and independent testing framework.

The dataset is divided into:

- Training set: 280 data points.
- Independent test set: 71 data points.

The test subset is not used for model training and provides an independent assessment of predictive performance.

The comparison focuses on several statistical indicators, including:

### Coefficient of Determination

\[
R^2=1-
\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}.
\]

### Root Mean Square Error

\[
RMSE=
\sqrt{\frac{1}{N}\sum_i(y_i-\hat y_i)^2}.
\]

### Mean Absolute Error

\[
MAE=\frac{1}{N}\sum_i|y_i-\hat y_i|.
\]

### Reduced Chi-Square

\[
\chi_{\mathrm{red}}^2=
\frac{1}{N_{\mathrm{dof}}}
\sum_i
\frac{(y_i-\hat y_i)^2}
{\sigma_{i,\mathrm{tot}}^2}.
\]

These complementary metrics are used to investigate predictive accuracy and consistency with experimental uncertainties.

## Residual and Pull Analysis

In addition to conventional regression metrics, residual and pull distributions are investigated to examine the statistical behavior of model predictions.

The normalized residual (pull) is defined as

\[
P_i=
\frac{F_{2,i}^{\mathrm{exp}}-
F_{2,i}^{\mathrm{pred}}}
{\sigma_{i,\mathrm{tot}}}.
\]

The diagnostic analysis includes:

- Experimental versus predicted structure-function values.
- Parity plots.
- Residual distributions.
- Pull distributions.
- Pulls versus Bjorken \(x\).
- Pulls versus \(Q^2\).
- Pulls versus predicted \(F_2\).
- Kinematic coverage and scaling-violation behavior.

These diagnostics provide additional information beyond global performance metrics and help assess possible systematic deviations in the predictions.

## Repository Contents

The main Python implementations are:

| Model | Python implementation |
|---|---|
| GPR | `BCDMS_GPR_analysis.py` |
| Gradient Boosting | `Gboost1.py` |
| MLP | `MLP.py` |
| SVR | `SVR_minimal_change_updated.py` |

The repository also includes the corresponding experimental dataset, prediction files, and generated diagnostic figures.

### Output Files

The analysis scripts generate numerical prediction outputs and diagnostic visualizations.

Depending on the model, the outputs include:

- Predicted proton structure-function values.
- Experimental and predicted values.
- Residuals and normalized residuals.
- Ensemble prediction information.
- Statistical performance indicators.
- Diagnostic plots in PNG and PDF formats.

## Installation

The project is implemented in Python.

Install the main dependencies using:

```bash
pip install numpy pandas matplotlib scipy scikit-learn
```

## Running the Analysis

Each model can be executed independently.

**Gaussian Process Regression**

```bash
python BCDMS_GPR_analysis.py
```

**Gradient Boosting**

```bash
python Gboost1.py
```

**Multi-Layer Perceptron**

```bash
python MLP.py
```

**Support Vector Regression**

```bash
python SVR_minimal_change_updated.py
```

Make sure that the corresponding dataset is available at the path specified in each Python script.

## Research Scope and Applications

This comparative investigation provides a machine-learning perspective on the reconstruction of the proton structure function using experimental DIS measurements.

The main research objectives are:

1. Comparing different machine-learning architectures for proton structure-function reconstruction.
2. Investigating the nonlinear dependence of \(F_2(x,Q^2)\) on DIS kinematic variables.
3. Evaluating model generalization using an independent experimental test subset.
4. Incorporating experimental uncertainties into the statistical analysis.
5. Examining prediction reliability through residual and pull diagnostics.
6. Investigating the potential of machine-learning approaches in phenomenological studies of proton structure.

The investigated methods are intended as complementary data-driven approaches to the conventional QCD-based description of proton structure.

## Citation

If you use the codes or results from this repository in your research, please cite the associated work:

**A. Elham Astaraki, Shahin Atashbar Tehrani, and Fatemeh Arbabifar,**

*A Comparative Study of Machine-Learning Models for the Proton Structure Function \(F_2(x,Q^2)\) Using BCDMS Data.*

Publication details and DOI will be added when available.

## Acknowledgments

The authors acknowledge the BCDMS experimental data, which provide the basis for the numerical investigations presented in this repository.

## Contact
For questions, scientific discussions, or collaboration inquiries:

**ُShahin Atashbar Tehrani**

Email:atashbart3@gmail.com


For questions, scientific discussions, or collaboration inquiries:

**Elham Astaraki**

Email: astaraki.elham@razi.ac.ir

---

**Research Areas:** Quantum Chromodynamics (QCD) | Deep Inelastic Scattering (DIS) | Proton Structure | Machine Learning | High-Energy Physics | Scientific Computing
