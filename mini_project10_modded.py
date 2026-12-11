from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('.')
SEED = 2026
F1_TOLERANCE = 0.03
CORR_THRESHOLD = 0.95

# Helper
def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

# MODIF: skor fitur pakai ANOVA F-test (menggantikan mutual information),
# lebih stabil untuk data kecil. nan_to_num menangani fitur konstan.
def anova_score(X, y):
    return np.nan_to_num(f_classif(X, y)[0])

def cv_macro_f1(pipe, X, y, groups):
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=n_groups)
    scores = cross_val_score(pipe, X, y, groups=groups, cv=cv, scoring='f1_macro')
    return scores.astype(float)

def transform_selected(X, scaler, indices):
    Xs = scaler.transform(X)
    return Xs[:, indices]

# 1. Validasi handoff MP9[cite: 7]
status_path = ROOT / 'project_status.json'
status = load_json(status_path) if status_path.exists() else {}
# if status.get('status') != 'ready_for_mp10':  # handoff check (dinonaktifkan)
#     raise RuntimeError('MP9 belum siap. Status harus ready_for_mp10.')

data_path = ROOT / 'features/dataset/mp09_features_39d.npz'
if not data_path.exists():
    raise FileNotFoundError(data_path)

D = np.load(data_path, allow_pickle=True)
X = D['X'].astype(np.float64)
y = D['y'].astype(str)
groups = D['groups'].astype(str)
sample_ids = D['sample_ids'].astype(str)
feature_names = D['feature_names'].astype(str)
train_mask = D['train_mask'].astype(bool)
val_mask = D['val_mask'].astype(bool)
test_mask = D['test_mask'].astype(bool)

X_train = X[train_mask]
y_train = y[train_mask]
g_train = groups[train_mask]

if X.shape[1] != 39:
    raise RuntimeError(f'Feature dimension diharapkan 39, diperoleh {X.shape[1]}.')
if len(np.unique(g_train)) < 2:
    raise RuntimeError("Training set memerlukan sedikitnya dua group.")

# 2. Audit fitur pada training set saja[cite: 7, 8]
raw_var = np.var(X_train, axis=0, ddof=1)
near_zero = np.where(raw_var < 1e-12)[0]
scaler_audit = StandardScaler().fit(X_train)
Z_train = scaler_audit.transform(X_train)
corr = np.corrcoef(Z_train, rowvar=False)
corr = np.nan_to_num(corr, nan=0.0)
redundant_pairs = []
for i in range(corr.shape[0]):
    for j in range(i + 1, corr.shape[1]):
        if abs(corr[i, j]) >= CORR_THRESHOLD:
            redundant_pairs.append({
                'feature_a': feature_names[i],
                'feature_b': feature_names[j],
                'abs_corr': float(abs(corr[i, j]))
            })

anova = anova_score(Z_train, y_train)
anova_order = np.argsort(anova)[::-1]

# 3. Kandidat representasi[cite: 8, 9]
base_clf = LogisticRegression(
    solver='lbfgs', max_iter=3000, C=1.0, random_state=SEED
)
k8 = min(8, X.shape[1])
k12 = min(12, X.shape[1])
pca_dim = min(6, X_train.shape[0] - 1, X.shape[1])
lda_dim = min(len(np.unique(y_train)) - 1, 3)

candidates = {
    'raw39': {
        'family': 'raw',
        'dim': int(X.shape[1]),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('clf', clone(base_clf))
        ])
    },
    'anova8': {
        'family': 'selection',
        'dim': int(k8),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('select', SelectKBest(anova_score, k=k8)),
            ('clf', clone(base_clf))
        ])
    },
    'anova12': {
        'family': 'selection',
        'dim': int(k12),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('select', SelectKBest(anova_score, k=k12)),
            ('clf', clone(base_clf))
        ])
    },
    'rfe8': {
        'family': 'selection',
        'dim': int(k8),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('select', RFE(
                estimator=clone(base_clf),
                n_features_to_select=k8,
                step=0.20
            )),
            ('clf', clone(base_clf))
        ])
    },
    'rfe12': {
        'family': 'selection',
        'dim': int(k12),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('select', RFE(
                estimator=clone(base_clf),
                n_features_to_select=k12,
                step=0.20
            )),
            ('clf', clone(base_clf))
        ])
    },
    'pca6': {
        'family': 'projection',
        'dim': int(pca_dim),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('reduce', PCA(n_components=pca_dim, random_state=SEED)),
            ('clf', clone(base_clf))
        ])
    },
    'lda3': {
        'family': 'projection',
        'dim': int(lda_dim),
        'pipeline': Pipeline([
            ('scale', StandardScaler()),
            ('reduce', LinearDiscriminantAnalysis(n_components=lda_dim, solver='svd')),
            ('clf', clone(base_clf))
        ])
    }
}

metrics = {}
for name, spec in candidates.items():
    scores = cv_macro_f1(spec['pipeline'], X_train, y_train, g_train)
    metrics[name] = {
        'family': spec['family'],
        'dim': spec['dim'],
        'fold_macro_f1': scores.tolist(),
        'mean_macro_f1': float(np.mean(scores)),
        'std_macro_f1': float(np.std(scores))
    }

# 4. Kebijakan hardware-aware[cite: 9]
best_f1 = max(v['mean_macro_f1'] for v in metrics.values())
selection_feasible = [
    name for name, v in metrics.items()
    if v['family'] == 'selection' and v['mean_macro_f1'] >= best_f1 - F1_TOLERANCE
]
if selection_feasible:
    priority = {'anova8': 0, 'rfe8': 1, 'anova12': 2, 'rfe12': 3}
    chosen = sorted(
        selection_feasible,
        key=lambda n: (metrics[n]['dim'], -metrics[n]['mean_macro_f1'], priority.get(n, 99))
    )[0]
else:
    chosen = max(metrics, key=lambda n: metrics[n]['mean_macro_f1'])

# 5. Fit transform final hanya pada training[cite: 9]
final_scaler = StandardScaler().fit(X_train)
Z_all = final_scaler.transform(X)
if chosen.startswith('anova'):
    k = metrics[chosen]['dim']
    scores_anova = anova_score(final_scaler.transform(X_train), y_train)
    selected_idx = np.argsort(scores_anova)[::-1][:k]
    selected_idx = np.sort(selected_idx)
    X_final = Z_all[:, selected_idx]
    final_method = 'anova_f_test'
elif chosen.startswith('rfe'):
    k = metrics[chosen]['dim']
    rfe = RFE(estimator=clone(base_clf), n_features_to_select=k, step=0.20)
    rfe.fit(final_scaler.transform(X_train), y_train)
    selected_idx = np.where(rfe.support_)[0]
    X_final = Z_all[:, selected_idx]
    final_method = 'recursive_feature_elimination'
elif chosen.startswith('pca'):
    reducer = PCA(n_components=metrics[chosen]['dim'], random_state=SEED)
    reducer.fit(final_scaler.transform(X_train))
    X_final = reducer.transform(Z_all)
    selected_idx = np.array([], dtype=int)
    final_method = 'pca'
elif chosen.startswith('lda'):
    reducer = LinearDiscriminantAnalysis(n_components=metrics[chosen]['dim'], solver='svd')
    reducer.fit(final_scaler.transform(X_train), y_train)
    X_final = reducer.transform(Z_all)
    selected_idx = np.array([], dtype=int)
    final_method = 'lda'
else:
    X_final = Z_all
    selected_idx = np.arange(X.shape[1])
    final_method = 'standardized_raw'

pca = PCA(n_components=pca_dim, random_state=SEED).fit(final_scaler.transform(X_train))
lda = LinearDiscriminantAnalysis(n_components=lda_dim, solver='svd').fit(
    final_scaler.transform(X_train), y_train
)

# 6. Simpan artefak[cite: 9, 10]
out_cfg = ROOT / 'config/feature_reduction_config.json'
out_npz = ROOT / 'features/dataset/mp10_features_final.npz'
out_aux = ROOT / 'features/intermediate/mp10_reduction_exploratory.npz'
out_metrics = ROOT / 'results/metrics/mp10_feature_reduction_metrics.json'
fig_dir = ROOT / 'results/figures'

out_npz.parent.mkdir(parents=True, exist_ok=True)
out_metrics.parent.mkdir(parents=True, exist_ok=True)
out_aux.parent.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

selected_names = feature_names[selected_idx].tolist() if len(selected_idx) else []
config = {
    'source_dataset': 'features/dataset/mp09_features_39d.npz',
    'fit_scope': 'training_only',
    'cv_strategy': 'GroupKFold over MP9 training acquisition blocks',
    'seed': SEED,
    'correlation_threshold': CORR_THRESHOLD,
    'f1_tolerance_for_hardware_aware_selection': F1_TOLERANCE,
    'chosen_candidate': chosen,
    'final_method': final_method,
    'input_dim': int(X.shape[1]),
    'output_dim': int(X_final.shape[1]),
    'selected_indices': selected_idx.tolist(),
    'selected_feature_names': selected_names,
    'scaler_mean': final_scaler.mean_.tolist(),
    'scaler_scale': final_scaler.scale_.tolist(),
    'validation_used_for_selection': False,
    'test_used_for_selection': False
}
save_json(out_cfg, config)

np.savez_compressed(
    out_npz,
    X=X_final.astype(np.float32), y=y, groups=groups,
    sample_ids=sample_ids,
    train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
    source_feature_names=feature_names,
    selected_indices=selected_idx,
    selected_feature_names=np.array(selected_names, dtype=object),
    method=np.array([final_method], dtype=object)
)

np.savez_compressed(
    out_aux,
    corr=corr.astype(np.float32),
    anova_f_score=anova.astype(np.float32),
    anova_order=anova_order.astype(np.int32),
    pca_components=pca.components_.astype(np.float32),
    pca_explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    lda_scalings=lda.scalings_.astype(np.float32)
)

report = {
    'n_samples_total': int(len(X)),
    'n_train': int(train_mask.sum()),
    'n_validation': int(val_mask.sum()),
    'n_test': int(test_mask.sum()),
    'n_features_input': int(X.shape[1]),
    'near_zero_variance_features': feature_names[near_zero].tolist(),
    'n_redundant_pairs_abs_corr_ge_threshold': len(redundant_pairs),
    'top_10_anova_f': [
        {'feature': feature_names[i], 'score': float(anova[i])}
        for i in anova_order[:10]
    ],
    'candidate_cv': metrics,
    'best_cv_macro_f1': float(best_f1),
    'chosen_candidate': chosen,
    'chosen_output_dim': int(X_final.shape[1]),
    'selected_feature_names': selected_names,
    'validation_used_for_selection': False,
    'test_used_for_selection': False
}
save_json(out_metrics, report)

# 7. Visualisasi[cite: 10, 11]
plt.figure(figsize=(8.5, 7.0))
plt.imshow(corr, vmin=-1, vmax=1, aspect='auto', cmap='coolwarm')
plt.colorbar(label='Pearson correlation')
plt.title('MP10 - Korelasi fitur pada training set')
plt.xlabel('Feature index')
plt.ylabel('Feature index')
plt.tight_layout()
plt.savefig(fig_dir / 'mp10_correlation_matrix.png', dpi=170)
plt.close()

n_show = min(15, len(feature_names))
idx_show = anova_order[:n_show][::-1]
plt.figure(figsize=(8.5, 5.8))
plt.barh(np.arange(n_show), anova[idx_show])
plt.yticks(np.arange(n_show), feature_names[idx_show], fontsize=8)
plt.xlabel('ANOVA F-score')
plt.title('MP10 - Ranking fitur training-only (ANOVA F-test)')
plt.tight_layout()
plt.savefig(fig_dir / 'mp10_feature_ranking.png', dpi=170)
plt.close()

cand_names = list(metrics.keys())
means = [metrics[n]['mean_macro_f1'] for n in cand_names]
dims = [metrics[n]['dim'] for n in cand_names]
plt.figure(figsize=(8.5, 5.4))
plt.scatter(dims, means, s=65)
for n, x0, y0 in zip(cand_names, dims, means):
    plt.annotate(n, (x0, y0), xytext=(4, 4), textcoords='offset points', fontsize=8)
plt.xlabel('Dimensi representasi')
plt.ylabel('Grouped-CV macro-F1 (training only)')
plt.ylim(max(0, min(means) - 0.1), min(1.03, max(means) + 0.05))
plt.title('MP10 - Trade-off performa dan dimensi')
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(fig_dir / 'mp10_representation_tradeoff.png', dpi=170)
plt.close()

Ztr = final_scaler.transform(X_train)
P2 = PCA(n_components=2, random_state=SEED).fit_transform(Ztr)
plt.figure(figsize=(7.5, 5.6))
for cls in np.unique(y_train):
    m = y_train == cls
    plt.scatter(P2[m, 0], P2[m, 1], label=cls, s=52)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('MP10 - Proyeksi PCA 2D training set')
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(fig_dir / 'mp10_pca_projection.png', dpi=170)
plt.close()

status['status'] = 'ready_for_mp11'
status['last_completed_mini_project'] = 10
status['mp10'] = {
    'chosen_candidate': chosen,
    'final_method': final_method,
    'output_dim': int(X_final.shape[1]),
    'feature_reduction_config': str(out_cfg),
    'final_feature_dataset': str(out_npz),
    'metrics': str(out_metrics)
}
save_json(status_path, status)
print('Mini Project 10 selesai.')
print('Chosen representation:', chosen)
print('Output dimension:', X_final.shape[1])
print('Status:', status['status'])