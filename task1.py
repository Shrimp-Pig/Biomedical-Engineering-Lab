"""
Brain-Computer Interface SVM Classifier
For EEG signal relaxation/focus state classification
USE RAW DATA AS INPUT -> preprocess -> band-power features -> SVM
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, recall_score
# ---- switch to SVM ----
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from scipy import signal
from scipy.stats import mode
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# =====================================
# Parameter Settings
# =====================================
class Config:
    # Dataset path settings
    DATASET_PATH = "bci_dataset_114-1"
    
    # ====== (SVM) model parameters ======
    SVM_KERNEL = 'rbf'          # 'rbf' is generally robust for EEG hand-crafted features
    SVM_C = 2.0                 # try {0.5, 1, 2, 5}
    SVM_GAMMA = 'scale'         # 'scale' / 'auto' or numeric
    SVM_CLASS_WEIGHT = 'balanced'  # handle imbalance a bit better

    # (kept for compatibility; not used by SVM)
    MAX_ITER = 60               # only affects display of placeholder loss curve text
    RANDOM_STATE = 42
    
    # Signal processing parameters
    SAMPLING_RATE = 500
    SEGMENT_LENGTH = 4         # seconds
    OVERLAP_RATIO = 0.4         # 60% overlap
    
    # Feature selection parameters
    FEATURE_SELECTION = True
    # We have 17 features (12 base + 5 ratios); choose top-k
    N_FEATURES_SELECT = 14
    USE_ZSCORE_RAW = True
    
    # === student preprocessing ===
    # Filter parameters (modifiable per README requirements)
    LOW_FREQ = 1.0              # Hz
    HIGH_FREQ = 40.0            # Hz
    
    # Band power frequency bands (modifiable per README requirements)
    DELTA_BAND = (1, 4)
    THETA_BAND = (4, 8)
    ALPHA_BAND = (8, 13)
    BETA_LOW_BAND = (13, 22)
    BETA_HIGH_BAND = (23, 32)
    GAMMA_BAND = (32, 40)
    # === student preprocessing ===

    # === student postprocessing ===
    MAJORITY_VOTING_WINDOW = 31
    OPTIMIZE_THRESHOLD = True   # optimize ROC threshold on a small holdout from train
    # === student postprocessing ===

# === student preprocessing ===
# Preprocessing Functions
def apply_notch_filter(data, notch_freq, sampling_rate, quality=30.0):
    """Apply notch filter to remove power line interference"""
    if sampling_rate <= 2 * notch_freq:
        return data
    b, a = signal.iirnotch(notch_freq, quality, sampling_rate)
    return signal.filtfilt(b, a, data)
# === student preprocessing ===

# === student preprocessing ===
def apply_baseline_correction(data):
    """Remove DC offset"""
    return data - np.mean(data)
# === student preprocessing ===

# === student preprocessing ===
def apply_bandpass_filter(data, low_freq, high_freq, sampling_rate):
    """Butterworth bandpass (1–40 Hz default)"""
    nyq = sampling_rate / 2
    low = max(0.01, low_freq / nyq)
    high = min(0.99, high_freq / nyq)
    if high <= low:
        return data
    b, a = signal.butter(4, [low, high], btype='band')
    return signal.filtfilt(b, a, data)
# === student preprocessing ===

# === student preprocessing ===
def compute_band_power(data, freq_band, sampling_rate):
    """Welch PSD integration within band"""
    nperseg = min(len(data), sampling_rate, 512)
    freqs, psd = signal.welch(data, sampling_rate, nperseg=nperseg, noverlap=nperseg//2)
    idx = np.logical_and(freqs >= freq_band[0], freqs <= freq_band[1])
    if not np.any(idx):
        return 0.0
    return np.trapz(psd[idx], freqs[idx])
# === student preprocessing ===

# === student preprocessing ===
def extract_band_power_features(segments, sampling_rate):
    """
    Features per segment:
      - 6 absolute powers (log1p)
      - 6 relative powers (sum-normalized)
      - 5 ratio features (alpha/beta, theta/alpha, (beta-alpha)/(beta+alpha), gamma/alpha, total beta)
    """
    n_segments = len(segments)
    n_bands = 6  # delta, theta, alpha, beta_low, beta_high, gamma
    n_ratio = 5
    n_features = n_bands * 2 + n_ratio
    features = np.zeros((n_segments, n_features))
    bands = [
        Config.DELTA_BAND, Config.THETA_BAND, Config.ALPHA_BAND,
        Config.BETA_LOW_BAND, Config.BETA_HIGH_BAND, Config.GAMMA_BAND
    ]
    for i, seg in enumerate(segments):
        band_powers = []
        total = 0.0
        for band in bands:
            p = compute_band_power(seg, band, sampling_rate)
            band_powers.append(p)
            total += p
        if total > 0:
            for j, ap in enumerate(band_powers):
                features[i, j] = np.log1p(ap)
                features[i, j + n_bands] = ap / total
            alpha_rel = band_powers[2] / total
            beta_low_rel = band_powers[3] / total
            beta_high_rel = band_powers[4] / total
            theta_rel = band_powers[1] / total
            gamma_rel = band_powers[5] / total
            alpha_beta = alpha_rel / (beta_low_rel + beta_high_rel + 1e-6)
            theta_alpha = theta_rel / (alpha_rel + 1e-6)
            beta_alpha_diff = (beta_low_rel + beta_high_rel - alpha_rel) / (beta_low_rel + beta_high_rel + alpha_rel + 1e-6)
            gamma_alpha = gamma_rel / (alpha_rel + 1e-6)
            beta_total = beta_low_rel + beta_high_rel
            features[i, n_bands*2 + 0] = np.log1p(alpha_beta)
            features[i, n_bands*2 + 1] = np.log1p(theta_alpha)
            features[i, n_bands*2 + 2] = beta_alpha_diff
            features[i, n_bands*2 + 3] = np.log1p(gamma_alpha)
            features[i, n_bands*2 + 4] = beta_total
        else:
            # degenerate case
            pass
    return features
# === student preprocessing ===

# === student preprocessing ===
def apply_zscore_normalization(data):
    """(Not used in final pipeline; kept for completeness)"""
    mean = np.mean(data); std = np.std(data)
    return (data - mean) / std if std != 0 else (data - mean)
# === student preprocessing ===

# Data Loading and Processing
def load_eeg_data(subject_path):
    """Load EEG data for a single subject"""
    relax_file = os.path.join(subject_path, "1.txt")
    focus_file = os.path.join(subject_path, "2.txt")
    
    try:
        relax_data = np.loadtxt(relax_file)
        focus_data = np.loadtxt(focus_file)
        return relax_data, focus_data
    except Exception as e:
        print(f"Error loading data for {subject_path}: {e}")
        return None, None

def create_segments(data, segment_length_samples, overlap_samples):
    """Split continuous EEG signal into multiple segments"""
    if len(data) < segment_length_samples:
        return np.array([]) # Return empty array if not enough data for one segment
    
    segments = []
    start = 0
    step = segment_length_samples - overlap_samples
    
    while start + segment_length_samples <= len(data):
        segment = data[start:start + segment_length_samples]
        segments.append(segment)
        start += step
    
    return np.array(segments)


# Model Definition and Training
class EnhancedBCIClassifier:
    """Enhanced Brain-Computer Interface Classifier (SVM)"""
    def __init__(self):
        # SVM classifier
        self.model = SVC(
            kernel=Config.SVM_KERNEL,
            C=Config.SVM_C,
            gamma=Config.SVM_GAMMA,
            class_weight=Config.SVM_CLASS_WEIGHT,
            probability=True,                   # enable predict_proba (Platt scaling)
            random_state=Config.RANDOM_STATE
        )
        self.scaler = StandardScaler()
        k_features = min(Config.N_FEATURES_SELECT, 17)
        self.feature_selector = SelectKBest(f_classif, k=k_features) if Config.FEATURE_SELECTION else None
        
    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        Xk = self.feature_selector.fit_transform(Xs, y) if self.feature_selector is not None else Xs
        self.model.fit(Xk, y)
        return self
    
    def predict(self, X):
        Xs = self.scaler.transform(X)
        Xk = self.feature_selector.transform(Xs) if self.feature_selector is not None else Xs
        return self.model.predict(Xk)
    
    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        Xk = self.feature_selector.transform(Xs) if self.feature_selector is not None else Xs
        return self.model.predict_proba(Xk)

    def get_loss_curve(self):
        # SVM has no iterative loss curve
        return []


# === student postprocessing ===
# Post-processing Functions
def majority_voting(predictions, window_size):
    """Sliding-window majority vote"""
    if window_size <= 1 or len(predictions) == 0:
        return predictions
    smoothed = np.zeros_like(predictions)
    for i in range(len(predictions)):
        s = max(0, i - window_size // 2)
        e = min(len(predictions), i + window_size // 2 + 1)
        window = predictions[s:e]
        m = mode(window, keepdims=True)
        smoothed[i] = m.mode[0] if len(m.mode) > 0 else predictions[i]
    return smoothed
# === student postprocessing ===

# === student postprocessing ===
def optimize_threshold_from_proba(y_test, y_proba):
    """Pick probability threshold by balancing accuracy and class recall symmetry"""
    if len(y_test) == 0 or y_proba.shape[1] < 2:
        return 0.5
    p1 = y_proba[:, 1]
    thresholds = np.linspace(0.35, 0.65, 20)
    best_t, best_score = 0.5, -1
    for th in thresholds:
        y_pred = (p1 >= th).astype(int)
        acc = accuracy_score(y_test, y_pred)
        r0 = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
        r1 = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        min_rec = min(r0, r1)
        if min_rec > 0 and acc > 0:
            harmonic = 2 * (acc * min_rec) / (acc + min_rec)
            balance = min(r0, r1) / max(r0, r1) if max(r0, r1) > 0 else 0
            score = 0.6 * harmonic + 0.4 * balance
        else:
            score = acc
        if score > best_score:
            best_score, best_t = score, th
    return best_t
# === student postprocessing ===

# === student postprocessing ===
def apply_threshold_to_proba(y_proba, threshold=0.5):
    """Convert probabilities to hard labels with a custom threshold"""
    if len(y_proba) == 0:
        return np.array([])
    return (y_proba[:, 1] >= threshold).astype(int)
# === student postprocessing ===

# Main Execution Functions
def load_all_subjects():
    """Load data from all subjects"""
    all_features = []
    all_labels = []
    all_subjects = []
    
    # Find all subject folders
    subject_folders = sorted(glob.glob(os.path.join(Config.DATASET_PATH, "S*")))
    
    if not subject_folders:
        print(f"Error: No subject folders found in {Config.DATASET_PATH}")
        return None, None, None
    
    for subject_folder in subject_folders:
        sid = os.path.basename(subject_folder)
        
        # Load data
        relax_data, focus_data = load_eeg_data(subject_folder)
        
        if relax_data is None or focus_data is None:
            continue

        # === Student Preprocessing ===
        # Apply baseline correction to remove DC offset
        relax = apply_baseline_correction(relax_data)
        focus = apply_baseline_correction(focus_data)
        
        # Apply notch filter to remove 60 Hz power line interference (Taiwan)
        relax = apply_notch_filter(relax, 60.0, Config.SAMPLING_RATE)
        focus = apply_notch_filter(focus, 60.0, Config.SAMPLING_RATE)
        
        # Apply bandpass filter (1-40 Hz) to preprocessed data
        relax = apply_bandpass_filter(relax, Config.LOW_FREQ, Config.HIGH_FREQ, Config.SAMPLING_RATE)
        focus = apply_bandpass_filter(focus, Config.LOW_FREQ, Config.HIGH_FREQ, Config.SAMPLING_RATE)

        if Config.USE_ZSCORE_RAW:
            relax = apply_zscore_normalization(relax)
            focus = apply_zscore_normalization(focus)
        # === Student Preprocessing ===
        
        # Check if segments were created successfully
        # Segmentation
        seg_len = int(Config.SEGMENT_LENGTH * Config.SAMPLING_RATE)
        overlap = int(seg_len * Config.OVERLAP_RATIO)
        relax_segs = create_segments(relax, seg_len, overlap)
        focus_segs = create_segments(focus, seg_len, overlap)
        if relax_segs.size == 0 or focus_segs.size == 0:
            print(f"Warning: Not enough data to create segments for {sid}. Skipping.")
            continue
        
        # === Student Preprocessing ===
        # Feature extraction
        relax_feat = extract_band_power_features(relax_segs, Config.SAMPLING_RATE)
        focus_feat = extract_band_power_features(focus_segs, Config.SAMPLING_RATE)
        
        # Robust normalization across both classes (per subject)
        both = np.vstack([relax_feat, focus_feat])
        median = np.median(both, axis=0)
        mad = np.median(np.abs(both - median), axis=0)
        mad = np.where(mad > 0, mad, 1.0)
        relax_feat = (relax_feat - median) / mad
        focus_feat = (focus_feat - median) / mad
        # === Student Preprocessing ===
        
        # Label data
        y_relax = np.zeros(len(relax_feat))
        y_focus = np.ones(len(focus_feat))

        subj_X = np.vstack([relax_feat, focus_feat])
        subj_y = np.hstack([y_relax, y_focus])
        subj_ids = [sid] * len(subj_y)
        
        all_features.append(subj_X)
        all_labels.append(subj_y)
        all_subjects.extend(subj_ids)
    
    if not all_features:
        print("Error: No valid data found")
        return None, None, None
    
    # Combine all data
    X = np.vstack(all_features)
    y = np.hstack(all_labels)

    return X, y, all_subjects

def leave_one_subject_out_validation():
    """Perform Leave-One-Subject-Out cross-validation"""
    print("Starting Leave-One-Subject-Out Cross-Validation with Band Power Features (SVM)...")
    
    # Load all data
    X, y, subjects = load_all_subjects()
    
    if X is None:
        return None
    
    # Get unique subject list
    unique_subjects = sorted(list(set(subjects)))
    
    # Store results
    results = {
        'accuracies': [],
        'confusion_matrices': [],
        'loss_curves': [],
        'subject_names': []
    }
    
    # Test each subject
    for test_subject in unique_subjects:
        # Split training and test sets
        train_mask = [s != test_subject for s in subjects]
        test_mask = [s == test_subject for s in subjects]
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Train model
        clf = EnhancedBCIClassifier().fit(X_train, y_train)
        
        # === student postprocessing ===
        # Get probability predictions
        y_proba = clf.predict_proba(X_test)
        
        # Optimize threshold if enabled
        if Config.OPTIMIZE_THRESHOLD:
            # We need a validation set to optimize threshold
            # For simplicity, we'll use a portion of the training data
            val_size = max(1, int(len(X_train) * 0.25))
            X_train_val = X_train[:val_size]
            y_train_val = y_train[:val_size]
            y_val_proba = clf.predict_proba(X_train_val)
            optimal_threshold = optimize_threshold_from_proba(y_train_val, y_val_proba)
            
            # Apply optimized threshold to test predictions
            y_pred = apply_threshold_to_proba(y_proba, optimal_threshold)
        else:
            # Use standard prediction with threshold 0.5
            y_pred = clf.predict(X_test)
        
        # Apply majority voting if enabled
        if Config.MAJORITY_VOTING_WINDOW > 1:
            y_pred = majority_voting(y_pred, Config.MAJORITY_VOTING_WINDOW)
        # === student postprocessing ===

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        
        # Store results
        results['accuracies'].append(accuracy)
        results['confusion_matrices'].append(cm)
        results['loss_curves'].append(clf.get_loss_curve())  # empty list for SVM
        results['subject_names'].append(test_subject)
        
        print(f"{test_subject}: Accuracy = {accuracy:.3f}")
    
    return results

def plot_results(results):
    """Plot result charts"""
    if results is None:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(35, 6))
    fig.suptitle('BCI Classifier (Band Power Features with Filtering & Post-processing, SVM) - LOSO Cross-Validation Results', fontsize=16)
    
    # 1. Accuracy distribution
    axes[0].bar(range(len(results['accuracies'])), results['accuracies'], 
                color=['green' if acc >= 0.7 else 'orange' if acc >= 0.6 else 'red' 
                       for acc in results['accuracies']])
    axes[0].set_title('Accuracy by Subject')
    axes[0].set_xlabel('Subject Index')
    axes[0].set_ylabel('Accuracy')
    axes[0].axhline(y=np.mean(results['accuracies']), color='r', linestyle='--', 
                    label=f'Mean: {np.mean(results["accuracies"]):.3f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1)
    
    # 2. Overall confusion matrix
    total_cm = np.sum(results['confusion_matrices'], axis=0)
    sns.heatmap(total_cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Relax', 'Focus'],
                yticklabels=['Relax', 'Focus'],
                ax=axes[1])
    axes[1].set_title('Overall Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    # 3. Training loss curves
    valid_loss_curves = [lc for lc in results['loss_curves'] if len(lc) > 0]
    if valid_loss_curves:
        for i, loss_curve in enumerate(valid_loss_curves[:5]):  # Show first 5
            axes[2].plot(loss_curve, alpha=0.7, label=f'S{i+1}')
        axes[2].set_title('Training Loss Curves (First 5 Subjects)')
        axes[2].set_xlabel('Iteration')
        axes[2].set_ylabel('Loss')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'No loss curves available', 
                     horizontalalignment='center', verticalalignment='center',
                     transform=axes[2].transAxes)
        axes[2].set_title('Training Loss Curves')
    
    plt.tight_layout()
    plt.savefig('your_final_results_svm.png', dpi=300, bbox_inches='tight')
    plt.show()

def predict_from_file(file_path, clf, median, mad):
    """
    給一個 EEG txt 檔（格式與 1.txt / 2.txt 相同）
    回傳：
        final_label: 0 = relax, 1 = focus
        y_final: 每個 segment 的平滑後預測
        y_proba: 每段的機率
    """

    # 1. 讀取原始資料
    data = np.loadtxt(file_path)

    # === 前處理（完全跟訓練一致）===
    data = apply_baseline_correction(data)
    data = apply_notch_filter(data, 60.0, Config.SAMPLING_RATE)
    data = apply_bandpass_filter(data, Config.LOW_FREQ, Config.HIGH_FREQ, Config.SAMPLING_RATE)
    
    if Config.USE_ZSCORE_RAW:
        data = apply_zscore_normalization(data)

    # 2. 分段（至少 2000 samples 才能切一段）
    seg_len = int(Config.SEGMENT_LENGTH * Config.SAMPLING_RATE)
    overlap = int(seg_len * Config.OVERLAP_RATIO)
    segments = create_segments(data, seg_len, overlap)

    if len(segments) == 0:
        raise ValueError(
            f"此檔案長度不足以產生 segment（至少需要 {seg_len} samples）"
        )

    # 3. 特徵提取
    feats = extract_band_power_features(segments, Config.SAMPLING_RATE)

    # 4. robust normalization（使用「訓練時」的 median + MAD）
    feats = (feats - median) / mad

    # 5. SVM 推論
    y_proba = clf.predict_proba(feats)
    y_pred = apply_threshold_to_proba(y_proba)

    # 6. 多段表決
    y_final = majority_voting(y_pred, Config.MAJORITY_VOTING_WINDOW)

    # 7. 整份文件的最終判斷
    final_label = 1 if np.mean(y_final) > 0.5 else 0

    return final_label, y_final, y_proba


def main():
    print("BCI EEG Classification (Band Power Features with Filtering & Post-processing) - Relaxation vs Concentration (SVM)")
    print("=" * 100)
    
    # Perform Leave-One-Subject-Out validation
    results = leave_one_subject_out_validation()
    
    if results is None:
        print("Validation failed!")
        return
    
    # Display overall results
    mean_accuracy = np.mean(results['accuracies'])
    std_accuracy = np.std(results['accuracies'])
    
    print(f"\nOverall Mean Accuracy: {mean_accuracy:.3f} ± {std_accuracy:.3f}")
    
    # Calculate and display accuracy for each class
    total_cm = np.sum(results['confusion_matrices'], axis=0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        # Calculate accuracy (Recall) for each class
        relax_accuracy = total_cm[0, 0] / np.sum(total_cm[0, :]) if np.sum(total_cm[0, :]) > 0 else 0
        concentration_accuracy = total_cm[1, 1] / np.sum(total_cm[1, :]) if np.sum(total_cm[1, :]) > 0 else 0
        
        # Calculate precision for each class
        relax_precision = total_cm[0, 0] / np.sum(total_cm[:, 0]) if np.sum(total_cm[:, 0]) > 0 else 0
        concentration_precision = total_cm[1, 1] / np.sum(total_cm[:, 1]) if np.sum(total_cm[:, 1]) > 0 else 0

    print(f"\nRelax Class:")
    print(f"  - Accuracy (Recall): {relax_accuracy:.3f} ({total_cm[0, 0]}/{np.sum(total_cm[0, :])})")
    print(f"  - Precision: {relax_precision:.3f} ({total_cm[0, 0]}/{np.sum(total_cm[:, 0])})")
    
    print(f"\nConcentration Class:")
    print(f"  - Accuracy (Recall): {concentration_accuracy:.3f} ({total_cm[1, 1]}/{np.sum(total_cm[1, :])})")
    print(f"  - Precision: {concentration_precision:.3f} ({total_cm[1, 1]}/{np.sum(total_cm[:, 1])})")
    
    # Plot results
    plot_results(results)
    
    print(f"\nResults saved to 'your_final_results_svm.png'")

if __name__ == "__main__":
    main()