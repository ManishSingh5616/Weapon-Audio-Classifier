import os
import math
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
 
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical


DATASET_PATH     = "/kaggle/input/datasets/manyevi/gunshot-audio-dataset/GunShot"
 
SAMPLE_RATE      = 16000
DURATION         = 3
SAMPLES_PER_FILE = SAMPLE_RATE * DURATION   # 48 000
 
N_MELS           = 128
N_FFT            = 1024
HOP_LENGTH       = 512
 
BATCH_SIZE       = 16
EPOCHS           = 30
 
TARGET_SAMPLES   = 1500
 
MINORITY_CLASSES = [
    "Machine Gun",
    "Shotgun",
    "SMG",
    "Sniper Rifle",
    "Revolver",
]
 
# Patch size for the Patch-CNN encoder
PATCH_H = 16    # frequency bins per patch
PATCH_W = 16    # time frames per patch
STRIDE_H = 8    # 50 % overlap in frequency axis
STRIDE_W = 8


#handcrafted-features

def extract_handcrafted_features(audio, sr):
 
    features = []
 
    # MFCC  (40)
    mfcc        = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean   = np.mean(mfcc, axis=1)
 
    # Delta  (40)
    delta       = librosa.feature.delta(mfcc)
    delta_mean  = np.mean(delta, axis=1)
 
    # Delta²  (40)
    delta2      = librosa.feature.delta(mfcc, order=2)
    delta2_mean = np.mean(delta2, axis=1)
 
    # Spectral Centroid  (1)
    centroid      = librosa.feature.spectral_centroid(y=audio, sr=sr)
    centroid_mean = np.mean(centroid)
 
    # Spectral Rolloff  (1)
    rolloff      = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    rolloff_mean = np.mean(rolloff)
 
    # Zero Crossing Rate  (1)
    zcr      = librosa.feature.zero_crossing_rate(audio)
    zcr_mean = np.mean(zcr)
 
    # RMS Energy  (1)
    rms      = librosa.feature.rms(y=audio)
    rms_mean = np.mean(rms)
 
    # Attack / Decay  (2)
    envelope   = np.abs(audio)
    peak       = np.argmax(envelope)
    attack_time = peak / sr
 
    peak_val  = envelope[peak]
    threshold = peak_val * 0.1
    decay_idx = peak
 
    while decay_idx < len(envelope) - 1 and envelope[decay_idx] > threshold:
        decay_idx += 1
 
    decay_time = (decay_idx - peak) / sr
 
    features.extend(mfcc_mean)
    features.extend(delta_mean)
    features.extend(delta2_mean)
    features.extend([
        centroid_mean,
        rolloff_mean,
        zcr_mean,
        rms_mean,
        attack_time,
        decay_time,
    ])
 
    return np.array(features, dtype=np.float32)   # shape: (129,)
 
 
#augmentation

def random_gain(audio):
    gain = np.random.uniform(0.8, 1.2)
    return audio * gain
 
 
def time_shift(audio):
    shift = np.random.randint(int(0.05 * len(audio)))
    return np.roll(audio, shift)
 
 
def add_noise(audio):
    noise = np.random.randn(len(audio))
    return audio + 0.003 * noise
 
 
def pitch_shift_audio(audio, sr):
    steps = np.random.uniform(-1, 1)
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)
 
 
def augment_audio(audio, sr):
    aug = np.random.choice(["gain", "shift", "noise", "pitch", "combo"])
    if   aug == "gain":  audio = random_gain(audio)
    elif aug == "shift": audio = time_shift(audio)
    elif aug == "noise": audio = add_noise(audio)
    elif aug == "pitch": audio = pitch_shift_audio(audio, sr)
    else:                # combo
        audio = random_gain(audio)
        audio = time_shift(audio)
        audio = add_noise(audio)
    return audio



def create_logmel(audio, sr):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-8)
    return log_mel          # shape: (128, T)
 


audio_paths  = []
audio_labels = []
 
classes = sorted(os.listdir(DATASET_PATH))
 
for label in classes:
    folder = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        if not file.lower().endswith(".wav"):
            continue
        audio_paths.append(os.path.join(folder, file))
        audio_labels.append(label)
 
class_files = defaultdict(list)
for path, label in zip(audio_paths, audio_labels):
    class_files[label].append(path)
 
X_spec = []
X_feat = []
y      = []
 
for label in class_files:
 
    files = class_files[label]
    print(label, len(files))
 
    # ── Original samples ──────────────────────────────
    for file_path in files:
        try:
            audio, sr = librosa.load(
                file_path, sr=SAMPLE_RATE, duration=DURATION
            )
            if len(audio) < SAMPLES_PER_FILE:
                audio = np.pad(audio, (0, SAMPLES_PER_FILE - len(audio)))
            else:
                audio = audio[:SAMPLES_PER_FILE]
 
            X_spec.append(create_logmel(audio, sr))
            X_feat.append(extract_handcrafted_features(audio, sr))
            y.append(label)
        except Exception as e:
            print(e)
 
    # ── Augmented samples for minority classes ────────
    if label in MINORITY_CLASSES and len(files) < TARGET_SAMPLES:
        needed = TARGET_SAMPLES - len(files)
        print(f"Generating {needed} augmented samples for {label}")
 
        for _ in range(needed):
            file_path = np.random.choice(files)
            try:
                audio, sr = librosa.load(
                    file_path, sr=SAMPLE_RATE, duration=DURATION
                )
                if len(audio) < SAMPLES_PER_FILE:
                    audio = np.pad(audio, (0, SAMPLES_PER_FILE - len(audio)))
                else:
                    audio = audio[:SAMPLES_PER_FILE]
 
                audio = augment_audio(audio, sr)
 
                X_spec.append(create_logmel(audio, sr))
                X_feat.append(extract_handcrafted_features(audio, sr))
                y.append(label)
            except Exception as e:
                print(e)
 
X_spec = np.array(X_spec)   # (N, 128, T)
X_feat = np.array(X_feat)   # (N, 129)
y      = np.array(y)
 
print("\nFinal Class Counts")
for cls in np.unique(y):
    print(cls, np.sum(y == cls))
 



T_RAW = X_spec.shape[2]
 
# Pad time so (T_PAD - PATCH_W) % STRIDE_W == 0
remainder = (T_RAW - PATCH_W) % STRIDE_W
T_PAD     = T_RAW + (STRIDE_W - remainder) % STRIDE_W
 
NPH         = (N_MELS - PATCH_H) // STRIDE_H + 1
NPW         = (T_PAD  - PATCH_W) // STRIDE_W + 1
NUM_PATCHES = NPH * NPW
 
print(f"\nSpectrogram   : {N_MELS} × {T_RAW}")
print(f"Padded time   : {T_PAD}")
print(f"Patch grid    : {NPH} × {NPW} = {NUM_PATCHES} patches  (50% overlap)")
 
# Pad spectrogram
pad_amt = T_PAD - T_RAW
X_spec  = np.pad(X_spec, ((0,0), (0,0), (0, pad_amt)))   # (N, 128, T_PAD)
X_spec  = X_spec[..., np.newaxis]                          # (N, 128, T_PAD, 1)
 
print(f"X_spec shape  : {X_spec.shape}")
print(f"X_feat shape  : {X_feat.shape}")




encoder   = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(classes)
y_cat     = to_categorical(y_encoded, num_classes)

#feature-scaling
scaler = StandardScaler()
X_feat = scaler.fit_transform(X_feat)
 



(
    X_spec_train, X_spec_test,
    X_feat_train, X_feat_test,
    y_train,      y_test,
) = train_test_split(
    X_spec, X_feat, y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_cat,
)



y_integers   = np.argmax(y_train, axis=1)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_integers),
    y=y_integers,
)
class_weights = dict(enumerate(class_weights))
print("\nClass weights:", class_weights)



def build_adjacency(nph, npw):
    
    N = nph * npw
    rows, cols = [], []
    for i in range(nph):
        for j in range(npw):
            node = i * npw + j
            rows.append(node); cols.append(node)          # self-loop
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < nph and 0 <= nj < npw:
                    nb = ni * npw + nj
                    rows.append(node); cols.append(nb)
 
    indices = list(zip(rows, cols))
    deg     = np.zeros(N, dtype=np.float32)
    for r, _ in indices:
        deg[r] += 1.0
    norm_vals = np.array([1.0 / deg[r] for r, _ in indices], dtype=np.float32)
 
    adj = tf.sparse.SparseTensor(
        indices=indices, values=norm_vals, dense_shape=(N, N)
    )
    return tf.sparse.reorder(adj)
 
ADJ = build_adjacency(NPH, NPW)




class OverlappingPatchExtractor(layers.Layer):
    
    def __init__(self, patch_h, patch_w, stride_h, stride_w, embed_dim=256, **kwargs):
        super().__init__(**kwargs)
        self.patch_h   = patch_h
        self.patch_w   = patch_w
        self.stride_h  = stride_h
        self.stride_w  = stride_w
        self.embed_dim = embed_dim
 
        # Shared CNN applied to every patch  →  local acoustic feature
        self.conv1 = layers.Conv2D(32, (3,3), padding="same", activation="relu")
        self.bn1   = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(64, (3,3), padding="same", activation="relu")
        self.bn2   = layers.BatchNormalization()
        self.pool  = layers.GlobalAveragePooling2D()
        self.proj  = layers.Dense(embed_dim)
        self.ln    = layers.LayerNormalization()
 
    def call(self, x, training=False):
        # x: (B, H, W, 1)
        B  = tf.shape(x)[0]
        ph, pw = self.patch_h, self.patch_w
        sh, sw = self.stride_h, self.stride_w
 
        # extract_patches: returns (B, n_h, n_w, ph*pw*C)
        patches = tf.image.extract_patches(
            images=x,
            sizes=[1, ph, pw, 1],
            strides=[1, sh, sw, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        n_h = tf.shape(patches)[1]
        n_w = tf.shape(patches)[2]
        N   = n_h * n_w
 
        # Reshape each patch to (ph, pw, 1) image
        patches = tf.reshape(patches, (B * N, ph, pw, 1))
 
        # Shared CNN
        p = self.conv1(patches, training=training)
        p = self.bn1(p,         training=training)
        p = self.conv2(p,       training=training)
        p = self.bn2(p,         training=training)
        p = self.pool(p)                             # (B*N, 64)
        p = self.proj(p)                             # (B*N, embed_dim)
 
        p = tf.reshape(p, (B, N, self.embed_dim))   # (B, N, embed_dim)
        p = self.ln(p)
        return p



class GraphAttentionLayer(layers.Layer):
    def __init__(self, out_dim, adj, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.out_dim = out_dim
        self.adj     = adj
        self.dropout = layers.Dropout(dropout_rate)
 
    def build(self, input_shape):
        in_dim = input_shape[-1]
        self.W     = self.add_weight(shape=(in_dim,      self.out_dim), initializer="glorot_uniform", name="W")
        self.a_src = self.add_weight(shape=(self.out_dim, 1),           initializer="glorot_uniform", name="a_src")
        self.a_dst = self.add_weight(shape=(self.out_dim, 1),           initializer="glorot_uniform", name="a_dst")
 
    def call(self, x, training=False):
        # x: (B, N, in_dim)
        Wh    = tf.matmul(x, self.W)                                       # (B, N, out_dim)
        e_src = tf.squeeze(tf.matmul(Wh, self.a_src), axis=-1)             # (B, N)
        e_dst = tf.squeeze(tf.matmul(Wh, self.a_dst), axis=-1)             # (B, N)
        e     = tf.nn.leaky_relu(
            tf.expand_dims(e_src, 2) + tf.expand_dims(e_dst, 1), alpha=0.2
        )                                                                   # (B, N, N)
 
        adj_dense = tf.sparse.to_dense(self.adj)                           # (N, N)
        mask      = (1.0 - adj_dense) * (-1e9)
        e         = e + mask
 
        alpha = tf.nn.softmax(e, axis=-1)                                  # (B, N, N)
        alpha = self.dropout(alpha, training=training)
 
        out = tf.matmul(alpha, Wh)                                         # (B, N, out_dim)
        return tf.nn.elu(out)



class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn  = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
        )
        self.ffn1  = layers.Dense(dff, activation="relu")
        self.ffn2  = layers.Dense(d_model)
        self.ln1   = layers.LayerNormalization(epsilon=1e-6)
        self.ln2   = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout_rate)
        self.drop2 = layers.Dropout(dropout_rate)
 
    def call(self, x, training=False):
        a = self.attn(x, x, training=training)
        a = self.drop1(a, training=training)
        x = self.ln1(x + a)
        f = self.ffn2(self.ffn1(x))
        f = self.drop2(f, training=training)
        x = self.ln2(x + f)
        return x



class CrossLevelAttention(layers.Layer):
    
    def __init__(self, fused_dim, **kwargs):
        super().__init__(**kwargs)
        # Shared scorer: maps each level's vector → scalar importance score
        self.scorer = layers.Dense(1)                    # no activation; softmax applied across levels
        self.proj   = layers.Dense(fused_dim, activation="relu")
        self.ln     = layers.LayerNormalization()
 
    def call(self, cnn_vec, gat_vec, tx_vec, training=False):
        # cnn_vec, gat_vec, tx_vec : each (B, fused_dim)
 
        # Stack into (B, 3, fused_dim)
        stacked = tf.stack([cnn_vec, gat_vec, tx_vec], axis=1)
 
        # Score each level → (B, 3, 1)
        scores = self.scorer(stacked)
 
        # Softmax across the 3 levels → (B, 3, 1)
        weights = tf.nn.softmax(scores, axis=1)
 
        # Weighted sum → (B, fused_dim)
        out = tf.reduce_sum(stacked * weights, axis=1)
 
        out = self.proj(out)
        out = self.ln(out)
        return out


EMBED_DIM   = 256
TX_DIM      = 256

# Spectrogram input
spec_input = layers.Input(shape=X_spec_train.shape[1:], name="spec_input")

# Overlapping Patch CNN
patch_embeds = OverlappingPatchExtractor(
    patch_h=PATCH_H, patch_w=PATCH_W,
    stride_h=STRIDE_H, stride_w=STRIDE_W,
    embed_dim=EMBED_DIM, name="overlap_patch_extractor",
)(spec_input)

# CNN-level representation  (before graph / temporal processing)
cnn_vec = layers.GlobalAveragePooling1D(name="cnn_gap")(patch_embeds)

# Graph Attention Network
gat_out = GraphAttentionLayer(
    out_dim=EMBED_DIM, adj=ADJ, dropout_rate=0.1, name="gat_layer"
)(patch_embeds)


# GAT-level representation
gat_vec = layers.GlobalAveragePooling1D(name="gat_gap")(gat_out) 

gat_proj = layers.Dense(TX_DIM, activation="relu", name="gat_proj")(gat_out)
# (B, 165, 256)
 
# Learnable positional embedding (one vector per patch position)
pos_emb  = layers.Embedding(
    input_dim=NUM_PATCHES, output_dim=TX_DIM, name="pos_embedding"
)(tf.range(NUM_PATCHES))                           # (165, 256) — broadcast over batch
gat_proj = gat_proj + pos_emb
 
tx = TransformerBlock(d_model=TX_DIM, num_heads=4, dff=512, dropout_rate=0.1, name="tx_block_1")(gat_proj)
tx = TransformerBlock(d_model=TX_DIM, num_heads=4, dff=512, dropout_rate=0.1, name="tx_block_2")(tx)
# (B, 165, 256)
 
# Transformer-level representation
tx_vec = layers.GlobalAveragePooling1D(name="tx_gap")(tx)



fused_spec = CrossLevelAttention(fused_dim=TX_DIM, name="cross_level_attn")(
    cnn_vec, gat_vec, tx_vec
)
# (B, 256)
 
fused_spec = layers.Dropout(0.3)(fused_spec)
spec_branch = layers.Dense(256, activation="relu", name="spec_dense")(fused_spec)
# (B, 256)
 
# ── Handcrafted Feature Branch  (unchanged from 4th model) ───────────────────
 
feat_input = layers.Input(shape=(X_feat_train.shape[1],), name="feat_input")
 
f = layers.Dense(128, activation="relu")(feat_input)
f = layers.BatchNormalization()(f)
f = layers.Dropout(0.3)(f)
f = layers.Dense(64, activation="relu")(f)
# (B, 64)
 
# ── Final Fusion  (unchanged from 4th model) ─────────────────────────────────
 
fusion  = layers.Concatenate(name="fusion")([spec_branch, f])
fusion  = layers.Dense(256, activation="relu")(fusion)
fusion  = layers.Dropout(0.4)(fusion)
outputs = layers.Dense(num_classes, activation="softmax", name="output")(fusion)



model = tf.keras.Model(inputs=[spec_input, feat_input], outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"],
)
 
model.summary()


callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=7,
        restore_best_weights=True, verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=4, min_lr=1e-6, verbose=1,
    ),
]



history = model.fit(
    [X_spec_train, X_feat_train],
    y_train,
    validation_data=([X_spec_test, X_feat_test], y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
)


preds = model.predict([X_spec_test, X_feat_test])
 
loss, acc = model.evaluate([X_spec_test, X_feat_test], y_test, verbose=1)
print(f"\nTest Accuracy: {acc:.4f}")
 
y_pred = np.argmax(preds, axis=1)
y_true = np.argmax(y_test, axis=1)
 
print("\n" + classification_report(y_true, y_pred, target_names=encoder.classes_))
 
macro_f1    = f1_score(y_true, y_pred, average="macro")
weighted_f1 = f1_score(y_true, y_pred, average="weighted")
print(f"Macro F1   : {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")



plt.figure(figsize=(12, 5))
 
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
 
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
 
plt.tight_layout()
plt.show()



cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_,
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix — 5th Model\n"
          "Overlapping Patch CNN + GAT + Transformer + Cross-Level Attention")
plt.tight_layout()
plt.show()
