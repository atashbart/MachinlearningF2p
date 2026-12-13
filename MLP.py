import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from scipy import stats

warnings.filterwarnings('ignore')

# ========== 1. Load Corrected Data ==========
data_filename = 'BCDMS_F2p_clean.csv'
if not os.path.exists(data_filename):
    data_filename = '[/mnt/data/BCDMS_F2p_clean.csv]'

df = pd.read_csv(data_filename)
print(f"Dataset shape: {df.shape}")
print(df.head())

# ========== 2. Preprocessing & Physics Weights ==========
df['logx'] = np.log10(df['x'])
df['logQ2'] = np.log10(df['Q^2'])
X = df[['logx', 'logQ2']]
y = df['F2_exp']
errors = df['total_err']
weights = 1.0 / (errors ** 2)

# ========== 3. Train/Test Split (Group-aware recommended if duplicates exist) ==========
X_train, X_test, y_train, y_test, w_train, w_test, err_train, err_test = train_test_split(
    X, y, weights, errors, test_size=0.2, random_state=42
)
print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")

# ========== 4. Feature Scaling ==========
scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

# ========== 5. Physics-Weighted MLP Ensemble ==========
class PhysicsMLPEnsemble:
    def __init__(self, n_ensemble=10, hidden_layer_sizes=(64, 64), random_state=42):
        self.models = []
        for i in range(n_ensemble):
            model = MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                activation='relu',
                solver='adam',
                alpha=1e-4,              # L2 regularization penalty
                batch_size=32,
                learning_rate_init=0.001,
                max_iter=1000,
                random_state=random_state + i
            )
            self.models.append(model)
        self.n_ensemble = n_ensemble

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        for model in self.models:
            # MLPRegressor supports sample_weight during fit via warm_start or direct fit if supported,
            # or we can train using sample weights if accepted by fit parameters in scikit-learn.
            # Standard MLPRegressor fit signature: fit(X, y, sample_weight=None) in modern sklearn.
            try:
                model.fit(X, y, sample_weight=sample_weight)
            except TypeError:
                # Fallback if sample_weight is handled differently
                model.fit(X, y)
        return self

    def predict(self, X, return_std=False):
        X = np.asarray(X)
        preds = []
        for model in self.models:
            preds.append(model.predict(X))
        preds = np.asarray(preds)
        
        mean_pred = preds.mean(axis=0)
        if return_std:
            # Epistemic uncertainty from ensemble variance
            std_pred = preds.std(axis=0, ddof=1)
            return mean_pred, std_pred
        return mean_pred

print("\nTraining Physics-Weighted MLP Ensemble...")
mlp_ensemble = PhysicsMLPEnsemble(n_ensemble=10, hidden_layer_sizes=(64, 64), random_state=42)
mlp_ensemble.fit(X_train_s, y_train, sample_weight=w_train)

# Predictions
y_train_pred, y_train_std = mlp_ensemble.predict(X_train_s, return_std=True)
y_test_pred, y_test_std = mlp_ensemble.predict(X_test_s, return_std=True)

# ========== 6. Physics & Statistical Metrics ==========
def calculate_physics_metrics(y_true, y_pred, err):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    chi2 = np.sum(((y_true - y_pred) / err) ** 2)
    dof = len(y_true)
    chi2_dof = chi2 / dof

    return {'R2': r2, 'MAE': mae, 'RMSE': rmse, 'Chi2_total': chi2, 'Chi2/dof': chi2_dof}

test_metrics = calculate_physics_metrics(y_test, y_test_pred, err_test)
train_metrics = calculate_physics_metrics(y_train, y_train_pred, err_train)

print("\n" + "="*45)
print("=== MLP Experimental & Physics Fit Quality ===")
print("="*45)
print("Test Set:")
for k, v in test_metrics.items():
    print(f"  {k:12s}: {v:.4f}")

print("\nTrain Set:")
for k, v in train_metrics.items():
    print(f"  {k:12s}: {v:.4f}")
print("="*45)

# ========== 7. Feature Importance ==========
perm = permutation_importance(
    mlp_ensemble.models[0], X_test_s, y_test,
    n_repeats=10, random_state=42
)
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': perm.importances_mean,
    'Std': perm.importances_std
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (Permutation - MLP):")
print(importance_df.to_string(index=False))

# ========== 8. F2 vs Q^2: Train vs Test ==========
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

unique_x = np.sort(df["x"].unique())
selected_x_indices = [
    len(unique_x) // 6,
    len(unique_x) // 3,
    2 * len(unique_x) // 3,
    -2,
]
selected_x_values = unique_x[selected_x_indices]

train_indices = X_train.index
test_indices = X_test.index

for ax, x_val in zip(axes, selected_x_values):
    sub = df[df["x"] == x_val].sort_values("Q^2")
    train_sub = sub.loc[sub.index.intersection(train_indices)]
    test_sub = sub.loc[sub.index.intersection(test_indices)]

    ax.errorbar(
        train_sub["Q^2"], train_sub["F2_exp"], yerr=train_sub["total_err"],
        fmt="o", color="0.55", ecolor="0.7", capsize=2, label=f"Train (n={len(train_sub)})"
    )
    ax.errorbar(
        test_sub["Q^2"], test_sub["F2_exp"], yerr=test_sub["total_err"],
        fmt="o", color="tab:blue", ecolor="tab:blue", capsize=3, label=f"Test (n={len(test_sub)})"
    )

    q2_grid = np.geomspace(sub["Q^2"].min(), sub["Q^2"].max(), 200)
    grid = pd.DataFrame({"logx": np.full(len(q2_grid), np.log10(x_val)), "logQ2": np.log10(q2_grid)})
    pred, pred_std = mlp_ensemble.predict(scaler.transform(grid), return_std=True)

    ax.plot(q2_grid, pred, color="tab:red", lw=2, label="MLP Ensemble")
    ax.fill_between(q2_grid, pred - pred_std, pred + pred_std, color="tab:red", alpha=0.18, label=r"MLP $\pm 1\sigma$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$Q^2\ [\mathrm{GeV}^2]$")
    ax.set_ylabel(r"$F_2^p(x,Q^2)$")
    ax.set_title(f"$x={x_val:g}$ (MLP)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("MLP_F2_Q2_train_vs_test.png", dpi=300)
plt.savefig("MLP_F2_Q2_train_vs_test.pdf")
plt.show()

# ========== 9. Pull Distribution and Evaluation Plots ==========
residuals = y_test - y_test_pred
normalized_residuals = residuals / err_test

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
axs[0].errorbar(y_test, y_test_pred, yerr=y_test_std, xerr=err_test, fmt='o', alpha=0.6, ecolor='lightgray', elinewidth=1, capsize=0)
axs[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Ideal')
axs[0].set_xlabel('Actual $F_2^p$ (Experiment)')
axs[0].set_ylabel('Predicted $F_2^p$ (MLP Model)')
axs[0].set_title(f'Actual vs Predicted ($R^2 = {test_metrics["R2"]:.3f}$)(MLP)')
axs[0].legend()
axs[0].grid(True, alpha=0.3)

axs[1].hist(normalized_residuals, bins=15, density=True, edgecolor='black', alpha=0.7, label='Residuals')
x_norm = np.linspace(-3.5, 3.5, 100)
axs[1].plot(x_norm, stats.norm.pdf(x_norm, 0, 1), 'r--', lw=2, label=r'Standard Normal $\mathcal{N}(0,1)$')
axs[1].set_xlabel(r'Pull: $(F_2^{\mathrm{exp}} - F_2^{\mathrm{pred}}) / \sigma_{\mathrm{exp}}$')
axs[1].set_ylabel('Probability Density')
axs[1].set_title('Normalized Residuals (MLP Pulls)(MLP)')
axs[1].legend()
axs[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('MLP_Evaluation_Pulls.png', dpi=300)
plt.savefig('MLP_Evaluation_Pulls.pdf')
plt.show()

# ========== 10. Save Full Predictions to CSV ==========
y_full_pred, y_full_std = mlp_ensemble.predict(scaler.transform(X), return_std=True)

full_results = pd.DataFrame({
    'x': df['x'],
    'Q^2': df['Q^2'],
    'F2_actual': y,
    'total_err': df['total_err'],
    'F2_pred': y_full_pred,
    'F2_model_std': y_full_std,
    'Residual': y - y_full_pred,
    'Pull': (y - y_full_pred) / df['total_err']
})

full_results.to_csv('MLP_Physics_Predictions.csv', index=False)
print("saved MLP_Physics_Predictions.csv.")

# ========== 11. Kinematic Plane Coverage ==========
plt.figure(figsize=(8, 6))
plt.scatter(10**X_train['logx'], 10**X_train['logQ2'], c='royalblue', alpha=0.6, s=35, label=f'Train Points ({len(X_train)})')
plt.scatter(10**X_test['logx'], 10**X_test['logQ2'], c='crimson', marker='^', alpha=0.9, s=45, edgecolors='k', label=f'Test Points ({len(X_test)})')
plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'Bjorken $x$', fontsize=12)
plt.ylabel(r'$Q^2\ [\mathrm{GeV}^2]$', fontsize=12)
plt.title(r'Kinematic Coverage of BCDMS Dataset $(x, Q^2)(MLP)$', fontsize=13)
plt.grid(True, which='both', linestyle='--', alpha=0.4)
plt.legend(fontsize=10, loc='upper left')
plt.tight_layout()
plt.savefig('MLP_Kinematic_Coverage.png', dpi=300)
plt.savefig('MLP_Kinematic_Coverage.pdf')
plt.show()

# ========== 12. Full Waterfall Scaling Violation Plot ==========
fig, ax = plt.subplots(figsize=(9, 12))
unique_x_all = np.sort(df['x'].unique())[::-1]
color_palette = plt.cm.viridis(np.linspace(0.1, 0.9, len(unique_x_all)))

for i, x_val in enumerate(unique_x_all):
    sub = df[df['x'] == x_val].sort_values('Q^2')
    offset = i * 0.15
    ax.errorbar(sub['Q^2'], sub['F2_exp'] + offset, yerr=sub['total_err'], fmt='o', color=color_palette[i], markersize=4, capsize=2, label=f'$x={x_val}$ (+{offset:.2f})' if offset > 0 else f'$x={x_val}$')
    
    q2_dense = np.geomspace(sub['Q^2'].min(), sub['Q^2'].max(), 100)
    grid_in = pd.DataFrame({'logx': np.log10(np.full_like(q2_dense, x_val)), 'logQ2': np.log10(q2_dense)})
    pred_dense = mlp_ensemble.predict(scaler.transform(grid_in))
    ax.plot(q2_dense, pred_dense + offset, color=color_palette[i], lw=1.5, alpha=0.85)

ax.set_xscale('log')
ax.set_xlabel(r'$Q^2\ [\mathrm{GeV}^2]$', fontsize=12)
ax.set_ylabel(r'$F_2^p(x, Q^2) + \mathrm{Offset}$', fontsize=12)
ax.set_title(r'Complete Scaling Violations - MLP Ensemble(MLP)', fontsize=13)
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
ax.grid(True, which='both', linestyle=':', alpha=0.4)
plt.tight_layout()
plt.savefig('MLP_Full_Waterfall_Scaling.png', dpi=300)
plt.savefig('MLP_Full_Waterfall_Scaling.pdf')
plt.show()

# ========== 13. Kinematic Pull Map & Residual Diagnostics ==========
df['F2_pred'] = y_full_pred
df['residual'] = df['F2_exp'] - df['F2_pred']
df['pull'] = df['residual'] / df['total_err']

train_mask = df.index.isin(X_train.index)
test_mask = df.index.isin(X_test.index)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
sc_train = ax1.scatter(df.loc[train_mask, 'x'], df.loc[train_mask, 'Q^2'], c=df.loc[train_mask, 'pull'], cmap='coolwarm', vmin=-3, vmax=3, s=40, alpha=0.85, edgecolors='k', linewidths=0.3, label=f'Train ({train_mask.sum()})')
sc_test = ax1.scatter(df.loc[test_mask, 'x'], df.loc[test_mask, 'Q^2'], c=df.loc[test_mask, 'pull'], cmap='coolwarm', vmin=-3, vmax=3, s=60, marker='^', alpha=0.95, edgecolors='k', linewidths=0.6, label=f'Test ({test_mask.sum()})')
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel(r'Bjorken $x$', fontsize=12)
ax1.set_ylabel(r'$Q^2\ [\mathrm{GeV}^2]$', fontsize=12)
ax1.set_title(r'Kinematic Pull Distribution (MLP)', fontsize=12)
ax1.grid(True, which='both', linestyle='--', alpha=0.35)
ax1.legend(loc='lower right', frameon=True, fontsize=10)
fig.colorbar(sc_test, ax=ax1, orientation='vertical', pad=0.02, shrink=0.9)

ax2.scatter(df.loc[train_mask, 'F2_pred'], df.loc[train_mask, 'pull'], color='steelblue', alpha=0.6, s=35, label='Train')
ax2.scatter(df.loc[test_mask, 'F2_pred'], df.loc[test_mask, 'pull'], color='crimson', alpha=0.85, marker='^', s=45, edgecolors='k', linewidths=0.4, label='Test')
ax2.axhline(0.0, color='black', lw=1.2)
ax2.axhline(1.0, color='darkorange', lw=1.0, linestyle='--', label=r'$\pm 1\sigma$ band')
ax2.axhline(-1.0, color='darkorange', lw=1.0, linestyle='--')
ax2.axhline(2.0, color='red', lw=1.0, linestyle=':', label=r'$\pm 2\sigma$ band')
ax2.axhline(-2.0, color='red', lw=1.0, linestyle=':')
ax2.set_xlabel(r'Predicted $F_2^p$ (MLP)', fontsize=12)
ax2.set_ylabel(r'Pull: $(F_2^{\mathrm{exp}} - F_2^{\mathrm{pred}})/\sigma_{\mathrm{tot}}$', fontsize=12)
ax2.set_title(r'Residual Pull vs. Predicted Magnitude (MLP)', fontsize=12)
ax2.set_ylim(-3.5, 3.5)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(loc='upper right', frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig('MLP_BCDMS_diagnostics.png', dpi=300)
plt.savefig('MLP_BCDMS_diagnostics.pdf')
plt.show()

print("All 13 sections for MLP Ensemble executed and saved successfully.")
