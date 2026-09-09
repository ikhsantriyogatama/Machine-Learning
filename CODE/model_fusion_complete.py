"""
Multi-Model Emotion Classification with Audio-Text Fusion
Enhanced with Comprehensive Visualizations
=========================================================
Models: BiLSTM, LSTM, BiLSTM+Transformer, LSTM+Transformer, XGBoost
Fusion: Intermediate (features concatenated before training)
"""

import os, re, random, time, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gensim
import joblib
from wordcloud import WordCloud
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, accuracy_score,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Bidirectional, Dense, Dropout,
    LayerNormalization, BatchNormalization, GlobalAveragePooling1D,
    GlobalMaxPooling1D, MultiHeadAttention, Concatenate, SpatialDropout1D
)
from tensorflow.keras.optimizers.legacy import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from tensorflow.keras.regularizers import l2
import tensorflow.keras.backend as K

import xgboost as xgb
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

# ============================================================================
# CONFIGURATION
# ============================================================================
SEED = 42
MAX_SEQ_LEN = 120
EMBEDDING_DIM = 300
NUM_HEADS = 4
BATCH_SIZE = 32
EPOCHS = 50
LR = 2e-3

np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

CSV_PATH = r"D:\Projek Machine Learning\datatrain.csv"
TEXT_DIR = r"D:\Projek Machine Learning\Text"
AUDIO_CSV = r"D:\Projek Machine Learning\audiopreprocessing.csv"
W2V_PATH = r"D:\Projek Machine Learning\wiki.id.vec"

# ============================================================================
# DICTIONARIES
# ============================================================================
slang = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "gk": "tidak", "ngga": "tidak",
    "bgt": "banget", "bngt": "banget", "yg": "yang", "aja": "saja",
    "gue": "saya", "gw": "saya", "gua": "saya", "lu": "kamu", "lo": "kamu",
    "emg": "memang", "emang": "memang", "gmn": "bagaimana", "gimana": "bagaimana",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum",
    "kyk": "seperti", "kayak": "seperti", "klo": "kalau", "kl": "kalau",
    "bs": "bisa", "tp": "tapi", "tpi": "tapi", "jg": "juga", "jga": "juga",
    "sm": "sama", "krn": "karena", "org": "orang", "bkn": "bukan",
    "dr": "dari", "dpt": "dapat", "dgn": "dengan", "dlm": "dalam",
    "skrg": "sekarang", "skg": "sekarang", "bsk": "besok", "kmrn": "kemarin",
    "sy": "saya", "ak": "aku", "aq": "aku", "u": "kamu",
    "makasih": "terimakasih", "makasi": "terimakasih", "thx": "terimakasih",
    "pls": "tolong", "plz": "tolong", "byk": "banyak", "bnyk": "banyak",
    "sgt": "sangat", "bnr": "benar", "bner": "benar",
    "btw": "omong-omong", "fyi": "informasi", "asap": "segera",
    "wkwk": "tertawa", "wkwkwk": "tertawa", "hehe": "tertawa", "hihi": "tertawa",
    "anjir": "kaget", "anjay": "kaget", "mantap": "bagus",
    "keren": "bagus", "cakep": "bagus", "jelek": "buruk", "parah": "buruk",
    "percaya": "percaya", "yakin": "yakin", "pasti": "pasti",
    "bangga": "bangga", "hebat": "hebat", "juara": "juara",
    "top": "hebat", "mantul": "mantap", "jos": "bagus",
    "oke": "baik", "ok": "baik", "siap": "setuju",
}

emotion_words = {
    'senang', 'bahagia', 'gembira', 'suka', 'cinta', 'sayang', 'tertawa', 'senyum',
    'riang', 'girang', 'sumringah', 'ceria', 'ria', 'puas', 'lega', 'nikmat',
    'sedih', 'duka', 'pilu', 'nelangsa', 'murung', 'menangis', 'kecewa',
    'galau', 'sepi', 'hampa', 'kosong', 'hancur', 'patah', 'luka',
    'marah', 'kesal', 'jengkel', 'benci', 'geram', 'emosi', 'dongkol',
    'muak', 'jijik', 'sebal', 'gondok', 'sewot', 'panas', 'naik',
    'takut', 'khawatir', 'cemas', 'ngeri', 'horror', 'serem', 'panik',
    'was', 'gentar', 'gemetar', 'tegang', 'gelisah', 'risau', 'waswas',
    'kaget', 'terkejut', 'wow', 'astaga', 'ternyata', 'heboh',
    'gila', 'anjay', 'anjir', 'waduh', 'aduh', 'lho', 'loh',
    'bangga', 'hebat', 'prestasi', 'berhasil', 'sukses', 'menang',
    'juara', 'unggul', 'terbaik', 'cemerlang', 'gemilang', 'luar',
    'biasa', 'istimewa', 'champion', 'top', 'mantap', 'keren',
    'jago', 'pintar', 'cerdas', 'brilian', 'genius', 'mahir',
    'terampil', 'ahli', 'master', 'expert', 'pro', 'handal',
    'tangguh', 'perkasa', 'gagah', 'berani', 'ksatria',
    'percaya', 'yakin', 'pasti', 'tentunya', 'terpercaya', 'andalkan',
    'jujur', 'benar', 'asli', 'nyata', 'valid', 'sah', 'resmi',
    'aman', 'tenang', 'damai', 'tenteram', 'harmonis', 'rukun',
    'setia', 'loyal', 'komitmen', 'dedikasi', 'konsisten', 'teguh',
    'kokoh', 'kuat', 'solid', 'mantap', 'stabil', 'tetap',
    'iman', 'faith', 'believe', 'confidence', 'reliability',
    'kredibel', 'bonafide', 'legitimate', 'otentik', 'genuine',
    'biasa', 'normal', 'standar', 'netral', 'datar', 'wajar',
    'umum', 'lazim', 'reguler', 'konvensional', 'sedang',
    'tidak', 'bukan', 'sangat', 'sekali', 'paling', 'lebih', 'kurang',
    'terlalu', 'amat', 'sungguh', 'benar', 'betul', 'banget',
}

EMOTION_SYNONYMS = {
    'senang': ['bahagia', 'gembira', 'suka', 'riang', 'ceria'],
    'bahagia': ['senang', 'gembira', 'suka', 'sumringah', 'puas'],
    'sedih': ['murung', 'pilu', 'kecewa', 'galau', 'duka'],
    'marah': ['kesal', 'jengkel', 'geram', 'dongkol', 'sebal'],
    'takut': ['khawatir', 'cemas', 'ngeri', 'was', 'gelisah'],
    'kaget': ['terkejut', 'heboh', 'gila', 'waduh'],
    'bangga': ['hebat', 'sukses', 'juara', 'unggul', 'cemerlang', 'terbaik'],
    'hebat': ['bangga', 'keren', 'mantap', 'jago', 'top'],
    'sukses': ['berhasil', 'menang', 'juara', 'cemerlang'],
    'juara': ['menang', 'unggul', 'terbaik', 'champion'],
    'pintar': ['cerdas', 'brilian', 'genius', 'jago'],
    'keren': ['mantap', 'hebat', 'top', 'bagus'],
    'percaya': ['yakin', 'pasti', 'aman', 'tenteram'],
    'yakin': ['pasti', 'percaya', 'mantap', 'teguh'],
    'jujur': ['benar', 'asli', 'nyata', 'terpercaya'],
    'setia': ['loyal', 'komitmen', 'teguh', 'kokoh'],
    'aman': ['tenang', 'damai', 'tenteram', 'stabil'],
}

stop_words = set(stopwords.words('indonesian')) - emotion_words

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\S+|#\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = [slang.get(w, w) for w in text.split()]
    words = [w for w in words if (w not in stop_words or w in emotion_words) and len(w) > 1]
    return ' '.join(words)

def augment_text(text, aggressive=False):
    aug_type = random.choice(['delete', 'swap', 'insert', 'synonym', 'synonym'])
    words = text.split()
    if not words: return text
    
    if aug_type == 'delete' and len(words) > 3:
        prob = 0.05 if aggressive else 0.1
        new_words = [w for w in words if random.random() > prob]
        return ' '.join(new_words) if new_words else text
    elif aug_type == 'swap' and len(words) >= 2:
        idx1, idx2 = random.sample(range(len(words)), 2)
        words[idx1], words[idx2] = words[idx2], words[idx1]
        return ' '.join(words)
    elif aug_type == 'insert':
        word = random.choice(words)
        pos = random.randint(0, len(words))
        words.insert(pos, word)
        return ' '.join(words)
    elif aug_type == 'synonym':
        for i, w in enumerate(words):
            if w in EMOTION_SYNONYMS:
                if aggressive or random.random() < 0.4:
                    words[i] = random.choice(EMOTION_SYNONYMS[w])
        return ' '.join(words)
    return text

def augment_dataset(df, min_samples=150):
    augmented = []
    for emotion in df['emotion'].unique():
        class_df = df[df['emotion'] == emotion]
        current = len(class_df)
        
        if emotion in ['Trust', 'Proud']:
            target = max(min_samples, int(current * 2.5))
            aggressive = True
        else:
            target = min_samples
            aggressive = False
        
        if current < target:
            need = target - current
            for i in range(need):
                sample = class_df.sample(1).iloc[0]
                aug_text = augment_text(sample['text'], aggressive=aggressive)
                if aggressive and random.random() < 0.5:
                    aug_text = augment_text(aug_text, aggressive=True)
                augmented.append({
                    'id': f"aug_{emotion}_{sample['id']}_{i}",
                    'emotion': emotion,
                    'text': aug_text
                })
    
    if augmented:
        df = pd.concat([df, pd.DataFrame(augmented)], ignore_index=True)
    return df

def add_bigrams(texts):
    bigram_texts = []
    for text in texts:
        words = text.split()
        tokens = words.copy()
        if len(words) > 1:
            bigrams = ['_'.join([words[i], words[i+1]]) for i in range(len(words)-1)]
            tokens.extend(bigrams)
        bigram_texts.append(' '.join(tokens))
    return bigram_texts

def create_audio_features(df):
    df = df.copy()
    df['log_rms'] = np.log1p(df['rms'])
    df['log_pitch'] = np.log1p(df['pitch_mean'])
    df['log_zcr'] = np.log1p(df['zcr'])
    df['pitch_cv'] = df['pitch_std'] / (df['pitch_mean'] + 1e-8)
    df['energy_intensity'] = df['rms'] * df['pitch_mean']
    df['speech_dynamics'] = df['zcr'] * df['rms']
    df['rms_normalized'] = df['rms'] / (df['rms'].max() + 1e-8)
    df['pitch_normalized'] = df['pitch_mean'] / (df['pitch_mean'].max() + 1e-8)
    return df

# ============================================================================
# NEURAL NETWORK COMPONENTS
# ============================================================================
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
    def build(self, input_shape):
        self.att = MultiHeadAttention(num_heads=self.num_heads, key_dim=self.embed_dim // self.num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(self.ff_dim, activation="gelu", kernel_regularizer=l2(1e-5)),
            Dropout(self.rate),
            Dense(self.embed_dim, kernel_regularizer=l2(1e-5)),
        ])
        self.ln1 = LayerNormalization(epsilon=1e-6)
        self.ln2 = LayerNormalization(epsilon=1e-6)
        self.drop1 = Dropout(self.rate)
        self.drop2 = Dropout(self.rate)
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.ln1(inputs)
        attn = self.att(x, x, training=training)
        attn = self.drop1(attn, training=training)
        out1 = inputs + attn
        x = self.ln2(out1)
        ffn = self.ffn(x, training=training)
        ffn = self.drop2(ffn, training=training)
        return out1 + ffn

def focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow((1 - y_pred), gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=-1))
    return loss_fn

# ============================================================================
# MODEL BUILDERS
# ============================================================================
def build_bilstm(vocab_size, emb_matrix, n_audio, num_classes):
    text_in = Input(shape=(MAX_SEQ_LEN,), name='text_input')
    audio_in = Input(shape=(n_audio,), name='audio_input')
    
    x = Embedding(vocab_size, EMBEDDING_DIM, weights=[emb_matrix], trainable=False)(text_in)
    x = SpatialDropout1D(0.2)(x)
    x = Bidirectional(LSTM(80, return_sequences=True, dropout=0.2))(x)
    x = Bidirectional(LSTM(64, return_sequences=False, dropout=0.2))(x)
    
    a = Dense(64, activation='relu')(audio_in)
    a = Dropout(0.3)(a)
    
    fused = Concatenate()([x, a])
    fused = Dense(128, activation='gelu')(fused)
    fused = Dropout(0.4)(fused)
    out = Dense(num_classes, activation='softmax')(fused)
    
    model = Model([text_in, audio_in], out)
    model.compile(Adam(LR), focal_loss(), ['accuracy'])
    return model

def build_lstm(vocab_size, emb_matrix, n_audio, num_classes):
    text_in = Input(shape=(MAX_SEQ_LEN,), name='text_input')
    audio_in = Input(shape=(n_audio,), name='audio_input')
    
    x = Embedding(vocab_size, EMBEDDING_DIM, weights=[emb_matrix], trainable=False)(text_in)
    x = SpatialDropout1D(0.2)(x)
    x = LSTM(80, return_sequences=True, dropout=0.2)(x)
    x = LSTM(64, return_sequences=False, dropout=0.2)(x)
    
    a = Dense(64, activation='relu')(audio_in)
    a = Dropout(0.3)(a)
    
    fused = Concatenate()([x, a])
    fused = Dense(128, activation='gelu')(fused)
    fused = Dropout(0.4)(fused)
    out = Dense(num_classes, activation='softmax')(fused)
    
    model = Model([text_in, audio_in], out)
    model.compile(Adam(LR), focal_loss(), ['accuracy'])
    return model

def build_bilstm_transformer(vocab_size, emb_matrix, n_audio, num_classes):
    text_in = Input(shape=(MAX_SEQ_LEN,), name='text_input')
    audio_in = Input(shape=(n_audio,), name='audio_input')
    
    x = Embedding(vocab_size, EMBEDDING_DIM, weights=[emb_matrix], trainable=False)(text_in)
    x = SpatialDropout1D(0.2)(x)
    x = Bidirectional(LSTM(80, return_sequences=True, dropout=0.2))(x)
    x = Bidirectional(LSTM(64, return_sequences=True, dropout=0.2))(x)
    x = TransformerBlock(128, NUM_HEADS, 256, 0.2)(x)
    x = TransformerBlock(128, NUM_HEADS, 256, 0.2)(x)
    x = GlobalAveragePooling1D()(x)
    
    a = Dense(64, activation='relu')(audio_in)
    a = Dropout(0.3)(a)
    
    fused = Concatenate()([x, a])
    fused = Dense(128, activation='gelu')(fused)
    fused = Dropout(0.4)(fused)
    out = Dense(num_classes, activation='softmax')(fused)
    
    model = Model([text_in, audio_in], out)
    model.compile(Adam(LR), focal_loss(), ['accuracy'])
    return model

def build_lstm_transformer(vocab_size, emb_matrix, n_audio, num_classes):
    text_in = Input(shape=(MAX_SEQ_LEN,), name='text_input')
    audio_in = Input(shape=(n_audio,), name='audio_input')
    
    x = Embedding(vocab_size, EMBEDDING_DIM, weights=[emb_matrix], trainable=False)(text_in)
    x = SpatialDropout1D(0.2)(x)
    x = LSTM(80, return_sequences=True, dropout=0.2)(x)
    x = LSTM(64, return_sequences=True, dropout=0.2)(x)
    x = TransformerBlock(64, NUM_HEADS, 128, 0.2)(x)
    x = TransformerBlock(64, NUM_HEADS, 128, 0.2)(x)
    x = GlobalAveragePooling1D()(x)
    
    a = Dense(64, activation='relu')(audio_in)
    a = Dropout(0.3)(a)
    
    fused = Concatenate()([x, a])
    fused = Dense(128, activation='gelu')(fused)
    fused = Dropout(0.4)(fused)
    out = Dense(num_classes, activation='softmax')(fused)
    
    model = Model([text_in, audio_in], out)
    model.compile(Adam(LR), focal_loss(), ['accuracy'])
    return model

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def plot_emotion_distribution(df_before, df_after, save_path='vis_emotion_distribution.png'):
    """Plot emotion distribution before and after augmentation"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Pie chart - Before
    emotions_before = df_before['emotion'].value_counts()
    colors = plt.cm.Set3(range(len(emotions_before)))
    axes[0, 0].pie(emotions_before.values, labels=emotions_before.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
    axes[0, 0].set_title('Emotion Distribution - Before Augmentation', fontsize=14, fontweight='bold')
    
    # Pie chart - After
    emotions_after = df_after['emotion'].value_counts()
    axes[0, 1].pie(emotions_after.values, labels=emotions_after.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
    axes[0, 1].set_title('Emotion Distribution - After Augmentation', fontsize=14, fontweight='bold')
    
    # Bar chart - Before
    emotions_before.plot(kind='barh', ax=axes[1, 0], color=colors)
    axes[1, 0].set_xlabel('Count')
    axes[1, 0].set_title('Sample Counts - Before Augmentation', fontsize=14, fontweight='bold')
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # Bar chart - After
    emotions_after.plot(kind='barh', ax=axes[1, 1], color=colors)
    axes[1, 1].set_xlabel('Count')
    axes[1, 1].set_title('Sample Counts - After Augmentation', fontsize=14, fontweight='bold')
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_text_length_analysis(df, save_path='vis_text_length_analysis.png'):
    """Analyze text length distribution"""
    df['text_length'] = df['text'].str.split().str.len()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Histogram
    for emotion in df['emotion'].unique():
        data = df[df['emotion'] == emotion]['text_length']
        axes[0].hist(data, alpha=0.5, label=emotion, bins=30)
    axes[0].set_xlabel('Text Length (words)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Text Length Distribution by Emotion', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Box plot
    df.boxplot(column='text_length', by='emotion', ax=axes[1])
    axes[1].set_xlabel('Emotion')
    axes[1].set_ylabel('Text Length (words)')
    axes[1].set_title('Text Length Box Plot by Emotion', fontsize=14, fontweight='bold')
    plt.suptitle('')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_wordclouds(df, save_path='vis_wordclouds.png'):
    """Generate word clouds"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    axes = axes.flatten()
    
    # Overall word cloud
    all_text = ' '.join(df['text'].values)
    wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(all_text)
    axes[0].imshow(wc, interpolation='bilinear')
    axes[0].set_title('Overall Word Cloud', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Per emotion word clouds
    for idx, emotion in enumerate(df['emotion'].unique(), 1):
        if idx >= len(axes):
            break
        emotion_text = ' '.join(df[df['emotion'] == emotion]['text'].values)
        if emotion_text.strip():
            wc = WordCloud(width=600, height=400, background_color='white', colormap='plasma').generate(emotion_text)
            axes[idx].imshow(wc, interpolation='bilinear')
            axes[idx].set_title(f'{emotion}', fontsize=12, fontweight='bold')
            axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(len(df['emotion'].unique()) + 1, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_audio_features(df, audio_cols, save_path='vis_audio_features.png'):
    """Visualize audio features distribution"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Violin plots for key features
    key_features = ['rms', 'pitch_mean', 'zcr']
    for idx, feat in enumerate(key_features):
        if feat in audio_cols:
            sns.violinplot(data=df, x='emotion', y=feat, ax=axes[idx//2, idx%2])
            axes[idx//2, idx%2].set_title(f'{feat.upper()} Distribution by Emotion', fontsize=12, fontweight='bold')
            axes[idx//2, idx%2].tick_params(axis='x', rotation=45)
    
    # Correlation heatmap
    corr_data = df[audio_cols].corr()
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, ax=axes[1, 1], cbar_kws={'shrink': 0.8})
    axes[1, 1].set_title('Audio Features Correlation', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_all_learning_curves(histories, save_path='vis_learning_curves.png'):
    """Plot learning curves for all models"""
    n_models = len(histories)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 4*n_models))
    if n_models == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (name, history) in enumerate(histories.items()):
        # Accuracy
        axes[idx, 0].plot(history['accuracy'], label='Train', linewidth=2)
        axes[idx, 0].plot(history['val_accuracy'], label='Validation', linewidth=2)
        axes[idx, 0].set_title(f'{name} - Accuracy', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('Epoch')
        axes[idx, 0].set_ylabel('Accuracy')
        axes[idx, 0].legend()
        axes[idx, 0].grid(alpha=0.3)
        
        # Loss
        axes[idx, 1].plot(history['loss'], label='Train', linewidth=2)
        axes[idx, 1].plot(history['val_loss'], label='Validation', linewidth=2)
        axes[idx, 1].set_title(f'{name} - Loss', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('Epoch')
        axes[idx, 1].set_ylabel('Loss')
        axes[idx, 1].legend()
        axes[idx, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_confusion_matrices(models_predictions, y_true, class_names, save_path='vis_confusion_matrices.png'):
    """Plot confusion matrices for all models"""
    n_models = len(models_predictions)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows))
    axes = axes.flatten() if n_models > 1 else [axes]
    
    for idx, (name, y_pred) in enumerate(models_predictions.items()):
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=axes[idx], cbar_kws={'label': 'Percentage'})
        axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    for idx in range(len(models_predictions), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_roc_curves(y_true, y_pred_proba, class_names, save_path='vis_roc_curves.png'):
    """Plot ROC curves for each class"""
    n_classes = len(class_names)
    y_true_bin = tf.keras.utils.to_categorical(y_true, n_classes)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        axes[i].plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.3f}')
        axes[i].plot([0, 1], [0, 1], 'k--', linewidth=1)
        axes[i].set_xlabel('False Positive Rate')
        axes[i].set_ylabel('True Positive Rate')
        axes[i].set_title(f'ROC Curve - {class_names[i]}', fontweight='bold')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_precision_recall_curves(y_true, y_pred_proba, class_names, save_path='vis_precision_recall.png'):
    """Plot Precision-Recall curves"""
    n_classes = len(class_names)
    y_true_bin = tf.keras.utils.to_categorical(y_true, n_classes)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
        
        axes[i].plot(recall, precision, linewidth=2, label=f'AP = {ap:.3f}')
        axes[i].set_xlabel('Recall')
        axes[i].set_ylabel('Precision')
        axes[i].set_title(f'Precision-Recall - {class_names[i]}', fontweight='bold')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_xgboost_feature_importance(model, feature_names, save_path='vis_xgboost_importance.png'):
    """Plot XGBoost feature importance"""
    importance = model.feature_importances_
    indices = np.argsort(importance)[-20:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importance[indices], color='steelblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features (XGBoost)', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_model_comparison_radar(results, save_path='vis_radar_comparison.png'):
    """Radar chart for model comparison"""
    metrics = ['test_acc', 'f1']
    model_names = list(results.keys())
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for name in model_names:
        values = [results[name][m] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=name)
        ax.fill(angles, values, alpha=0.15)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(['Test Accuracy', 'F1 Score'])
    ax.set_ylim(0, 1)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_training_time_comparison(results, save_path='vis_training_time.png'):
    """Compare training times"""
    names = list(results.keys())
    times = [results[n]['time'] for n in names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(names, times, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(names))))
    plt.xlabel('Training Time (seconds)')
    plt.title('Model Training Time Comparison', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    
    for bar, time in zip(bars, times):
        plt.text(time + 1, bar.get_y() + bar.get_height()/2, 
                f'{time:.1f}s', va='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_classification_report_heatmap(y_true, y_pred, class_names, model_name, save_path='vis_classification_heatmap.png'):
    """Visualize classification report as heatmap"""
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    data = np.array([precision, recall, f1]).T
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(data, annot=True, fmt='.3f', cmap='YlGnBu',
               xticklabels=['Precision', 'Recall', 'F1-Score'],
               yticklabels=class_names, cbar_kws={'label': 'Score'})
    plt.title(f'Classification Metrics Heatmap - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_per_class_accuracy(models_predictions, y_true, class_names, save_path='vis_per_class_accuracy.png'):
    """Compare per-class accuracy across models"""
    n_classes = len(class_names)
    model_names = list(models_predictions.keys())
    
    accuracies = np.zeros((len(model_names), n_classes))
    
    for i, (name, y_pred) in enumerate(models_predictions.items()):
        for j, cls in enumerate(range(n_classes)):
            mask = y_true == cls
            if mask.sum() > 0:
                accuracies[i, j] = (y_pred[mask] == y_true[mask]).mean()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(n_classes)
    width = 0.8 / len(model_names)
    
    for i, name in enumerate(model_names):
        offset = (i - len(model_names)/2) * width + width/2
        ax.bar(x + offset, accuracies[i], width, label=name)
    
    ax.set_xlabel('Emotion Class')
    ax.set_ylabel('Accuracy')
    ax.set_title('Per-Class Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

# ============================================================================
# MAIN FUNCTION
# ============================================================================
def main():
    print("="*70)
    print("Multi-Model Emotion Classification with Audio-Text Fusion")
    print("="*70)
    
    # [1] Load Text Data
    print("\n[1] Loading text data...")
    df_csv = pd.read_csv(CSV_PATH)
    if 'id' not in df_csv.columns:
        df_csv.reset_index(inplace=True)
        df_csv.rename(columns={'index': 'id'}, inplace=True)
    df_csv["id"] = df_csv["id"].astype(str)
    
    text_files = os.listdir(TEXT_DIR)
    df_text = pd.DataFrame({
        "id": [re.match(r"(\d+)", f).group(1) if re.match(r"(\d+)", f) else None for f in text_files],
        "text_file": text_files
    }).dropna(subset=["id"])
    df_text["id"] = df_text["id"].astype(str)
    df_text["text_path"] = df_text["text_file"].apply(lambda x: os.path.join(TEXT_DIR, x))
    df = df_text.merge(df_csv[["id", "emotion"]], on="id", how="left")
    
    def read_text(path):
        try:
            with open(path, 'r', encoding='utf-8') as f: return f.read().strip()
        except: return ""
    df["text"] = df["text_path"].apply(read_text)
    df = df[["id", "emotion", "text"]].dropna()
    
    df['emotion'] = df['emotion'].str.strip().str.capitalize()
    mapping = {
        'Bangga': 'Proud', 'Percaya': 'Trust', 'Loyalty': 'Trust', 'Faith': 'Trust',
        'Terkejut': 'Surprise', 'Kaget': 'Surprise', 'Sad': 'Sadness', 'Marah': 'Anger',
        'Love': 'Joy'
    }
    df['emotion'] = df['emotion'].replace(mapping)
    valid_emotions = ['Proud', 'Trust', 'Joy', 'Surprise', 'Neutral', 'Sadness', 'Fear', 'Anger']
    df = df[df['emotion'].isin(valid_emotions)]
    print(f"    Text samples: {len(df)}")
    
    # [2] Load Audio Data
    print("\n[2] Loading audio data...")
    df_audio = pd.read_csv(AUDIO_CSV)
    df_audio['id'] = df_audio['id'].astype(str)
    df_audio = create_audio_features(df_audio)
    audio_feat_cols = ['rms', 'pitch_mean', 'pitch_std', 'zcr', 'log_rms', 
                       'log_pitch', 'log_zcr', 'pitch_cv', 'energy_intensity', 'speech_dynamics',
                       'rms_normalized', 'pitch_normalized']
    print(f"    Audio samples: {len(df_audio)}")
    
    # [3] Merge
    print("\n[3] Merging text and audio...")
    df_merged = df.merge(df_audio[['id'] + audio_feat_cols], on='id', how='inner')
    df_merged = df_merged.dropna()
    print(f"    Merged samples: {len(df_merged)}")
    
    # [4] Preprocess
    print("\n[4] Preprocessing text...")
    df_merged['text'] = df_merged['text'].apply(preprocess)
    df_merged = df_merged[df_merged['text'].str.len() > 0]
    
    df_before_aug = df_merged.copy()
    
    # [5] Augment
    print("\n[5] Augmenting dataset...")
    df_merged = augment_dataset(df_merged, min_samples=100)
    print(f"    After augmentation: {len(df_merged)}")
    
    # [6] Encode labels
    le = LabelEncoder()
    df_merged['label'] = le.fit_transform(df_merged['emotion'])
    num_classes = len(le.classes_)
    print(f"    Classes: {list(le.classes_)}")
    
    # [7] Split
    print("\n[6] Splitting data (70/15/15)...")
    train_df, temp_df = train_test_split(df_merged, test_size=0.3, random_state=SEED, stratify=df_merged['label'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED, stratify=temp_df['label'])
    print(f"    Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # [8] Tokenize
    print("\n[7] Tokenizing text with bigrams...")
    train_df['text_ngram'] = add_bigrams(train_df['text'].tolist())
    val_df['text_ngram'] = add_bigrams(val_df['text'].tolist())
    test_df['text_ngram'] = add_bigrams(test_df['text'].tolist())
    all_texts_ngram = add_bigrams(df_merged['text'].tolist())
    
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(all_texts_ngram)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"    Vocabulary size: {vocab_size}")
    
    X_train_text = pad_sequences(tokenizer.texts_to_sequences(train_df['text_ngram']), maxlen=MAX_SEQ_LEN)
    X_val_text = pad_sequences(tokenizer.texts_to_sequences(val_df['text_ngram']), maxlen=MAX_SEQ_LEN)
    X_test_text = pad_sequences(tokenizer.texts_to_sequences(test_df['text_ngram']), maxlen=MAX_SEQ_LEN)
    
    audio_scaler = StandardScaler()
    X_train_audio = audio_scaler.fit_transform(train_df[audio_feat_cols].values)
    X_val_audio = audio_scaler.transform(val_df[audio_feat_cols].values)
    X_test_audio = audio_scaler.transform(test_df[audio_feat_cols].values)
    n_audio = len(audio_feat_cols)
    
    y_train = train_df['label'].values
    y_val = val_df['label'].values
    y_test = test_df['label'].values
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)
    
    # [9] Load embeddings
    print("\n[8] Loading Word2Vec embeddings...")
    try:
        w2v = gensim.models.KeyedVectors.load_word2vec_format(W2V_PATH, binary=False)
        emb_matrix = np.zeros((vocab_size, EMBEDDING_DIM))
        for word, i in tokenizer.word_index.items():
            if word in w2v:
                emb_matrix[i] = w2v[word]
            else:
                emb_matrix[i] = np.random.uniform(-0.05, 0.05, EMBEDDING_DIM)
        print(f"    Embedding matrix: {emb_matrix.shape}")
    except Exception as e:
        print(f"    Error: {e}")
        print("    Using random embeddings...")
        emb_matrix = np.random.uniform(-0.05, 0.05, (vocab_size, EMBEDDING_DIM))
    
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    
    RESULTS = {}
    MODELS = {}
    HISTORIES = {}
    
    model_configs = [
        ('BiLSTM', build_bilstm),
        ('LSTM', build_lstm),
        ('BiLSTM_Transformer', build_bilstm_transformer),
        ('LSTM_Transformer', build_lstm_transformer),
    ]
    
    # [10] Train DL Models
    print("\n" + "="*70)
    print("TRAINING DEEP LEARNING MODELS")
    print("="*70)
    
    for name, builder in model_configs:
        print(f"\n--- Training {name} ---")
        start = time.time()
        
        model = builder(vocab_size, emb_matrix, n_audio, num_classes)
        history = model.fit(
            [X_train_text, X_train_audio], y_train_cat,
            validation_data=([X_val_text, X_val_audio], y_val_cat),
            epochs=EPOCHS, batch_size=BATCH_SIZE,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        train_time = time.time() - start
        
        y_pred = np.argmax(model.predict([X_test_text, X_test_audio]), axis=1)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average='weighted')
        
        y_train_pred = np.argmax(model.predict([X_train_text, X_train_audio]), axis=1)
        train_acc = accuracy_score(y_train, y_train_pred)
        
        RESULTS[name] = {
            'train_acc': train_acc, 'test_acc': test_acc, 'f1': test_f1,
            'gap': train_acc - test_acc, 'time': train_time
        }
        MODELS[name] = model
        HISTORIES[name] = history.history
        
        print(f"    Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%")
    
    # [11] Train XGBoost
    print("\n--- Training XGBoost ---")
    start = time.time()
    
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
    X_train_tfidf = tfidf.fit_transform(train_df['text']).toarray()
    X_val_tfidf = tfidf.transform(val_df['text']).toarray()
    X_test_tfidf = tfidf.transform(test_df['text']).toarray()
    
    X_train_xgb = np.hstack([X_train_tfidf, X_train_audio])
    X_val_xgb = np.hstack([X_val_tfidf, X_val_audio])
    X_test_xgb = np.hstack([X_test_tfidf, X_test_audio])
    
    xgb_model = xgb.XGBClassifier(
        max_depth=4, learning_rate=0.08, n_estimators=150,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
        reg_alpha=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=-1,
        early_stopping_rounds=15
    )
    xgb_model.fit(X_train_xgb, y_train, eval_set=[(X_val_xgb, y_val)], verbose=False)
    
    train_time = time.time() - start
    y_pred_xgb = xgb_model.predict(X_test_xgb)
    y_train_pred_xgb = xgb_model.predict(X_train_xgb)
    
    RESULTS['XGBoost'] = {
        'train_acc': accuracy_score(y_train, y_train_pred_xgb),
        'test_acc': accuracy_score(y_test, y_pred_xgb),
        'f1': f1_score(y_test, y_pred_xgb, average='weighted'),
        'gap': accuracy_score(y_train, y_train_pred_xgb) - accuracy_score(y_test, y_pred_xgb),
        'time': train_time
    }
    MODELS['XGBoost'] = xgb_model
    
    print(f"    Train Acc: {RESULTS['XGBoost']['train_acc']*100:.2f}%, Test Acc: {RESULTS['XGBoost']['test_acc']*100:.2f}%")
    
    # [12] Results
    print("\n" + "="*70)
    print("MODEL COMPARISON RESULTS")
    print("="*70)
    print(f"\n{'Model':<25} {'Train Acc':>10} {'Test Acc':>10} {'F1':>8} {'Gap':>8} {'Time':>8}")
    print("-"*70)
    for name, res in RESULTS.items():
        print(f"{name:<25} {res['train_acc']*100:>9.2f}% {res['test_acc']*100:>9.2f}% {res['f1']:>8.4f} {res['gap']*100:>7.2f}% {res['time']:>7.1f}s")
    
    best_name = max(RESULTS, key=lambda x: RESULTS[x]['f1'])
    print(f"\nBest Model: {best_name} (F1: {RESULTS[best_name]['f1']:.4f})")
    
    # [13] Save models
    print("\n[9] Saving models...")
    for name, model in MODELS.items():
        if name == 'XGBoost':
            joblib.dump(model, f'fusion_{name.lower()}.pkl')
        else:
            model.save(f'fusion_{name.lower()}.keras')
    
    if best_name == 'XGBoost':
        joblib.dump(MODELS[best_name], 'fusion_best_model.pkl')
    else:
        MODELS[best_name].save('fusion_best_model.keras')
    
    joblib.dump({
        'label_encoder': le,
        'tokenizer': tokenizer,
        'audio_scaler': audio_scaler,
        'tfidf': tfidf,
        'audio_features': audio_feat_cols,
        'best_model': best_name,
        'results': RESULTS
    }, 'fusion_artifacts.pkl')
    print("    Models saved!")
    
    # [14] COMPREHENSIVE VISUALIZATIONS
    print("\n[10] Creating comprehensive visualizations...")
    
    # 1. Emotion Distribution
    plot_emotion_distribution(df_before_aug, df_merged)
    
    # 2. Text Length Analysis
    plot_text_length_analysis(df_merged)
    
    # 3. Word Clouds
    plot_wordclouds(df_merged)
    
    # 4. Audio Features
    plot_audio_features(df_merged, audio_feat_cols)
    
    # 5. All Learning Curves
    plot_all_learning_curves(HISTORIES)
    
    # 6. Confusion Matrices for all models
    models_preds = {}
    for name in MODELS.keys():
        if name == 'XGBoost':
            models_preds[name] = y_pred_xgb
        else:
            models_preds[name] = np.argmax(MODELS[name].predict([X_test_text, X_test_audio]), axis=1)
    plot_confusion_matrices(models_preds, y_test, le.classes_)
    
    # 7. ROC Curves (best model)
    if best_name == 'XGBoost':
        y_pred_proba = xgb_model.predict_proba(X_test_xgb)
    else:
        y_pred_proba = MODELS[best_name].predict([X_test_text, X_test_audio])
    plot_roc_curves(y_test, y_pred_proba, le.classes_)
    
    # 8. Precision-Recall Curves
    plot_precision_recall_curves(y_test, y_pred_proba, le.classes_)
    
    # 9. XGBoost Feature Importance
    if 'XGBoost' in MODELS:
        tfidf_features = [f"tfidf_{i}" for i in range(X_train_tfidf.shape[1])]
        all_features = tfidf_features + audio_feat_cols
        plot_xgboost_feature_importance(xgb_model, all_features)
    
    # 10. Model Comparison Radar
    plot_model_comparison_radar(RESULTS)
    
    # 11. Training Time Comparison
    plot_training_time_comparison(RESULTS)
    
    # 12. Classification Report Heatmap
    plot_classification_report_heatmap(y_test, models_preds[best_name], 
                                      le.classes_, best_name)
    
    # 13. Per-class Accuracy
    plot_per_class_accuracy(models_preds, y_test, le.classes_)
    
    print("\n" + "="*70)
    print(f"CLASSIFICATION REPORT - {best_name}")
    print("="*70)
    print(classification_report(y_test, models_preds[best_name], target_names=le.classes_))
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED!")
    print("="*70)

if __name__ == "__main__":
    main()