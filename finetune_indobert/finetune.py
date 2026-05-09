import os
import torch
import numpy as np
import pandas as pd
import random
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

# ==============================================================================
# 1. Konfigurasi Model dan Tokenizer
# ==============================================================================
MODEL_NAME = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Kita melakukan klasifikasi biner: 1=Kalimat/Kata Benar, 0=Mengandung Typo
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2) 

# ==============================================================================
# 2. Fungsi Membuat Typo Buatan (Berdasarkan Levenshtein)
# ==============================================================================
def generate_typo(text):
    """
    Fungsi ini akan membuat typo buatan dari kalimat yang benar.
    Typo disimulasikan mirip dengan error Levenshtein: insert, delete, replace, swap.
    """
    words = text.split()
    if len(words) == 0:
        return text
    
    # Pilih 1-2 kata acak untuk diberi typo
    num_typos = 1 if len(words) < 5 else 2
    
    for _ in range(num_typos):
        idx = random.randint(0, len(words)-1)
        word = words[idx]
        
        # Hanya ubah kata yang panjangnya > 3 agar tidak terlalu merusak konteks
        if len(word) > 3:
            typo_type = random.choice(['delete', 'insert', 'replace', 'swap'])
            # Ubah karakter di tengah kata saja agar menyerupai typo natural
            char_idx = random.randint(1, len(word)-2)
            
            if typo_type == 'delete':
                word = word[:char_idx] + word[char_idx+1:]
            elif typo_type == 'insert':
                random_char = random.choice('abcdefghijklmnopqrstuvwxyz')
                word = word[:char_idx] + random_char + word[char_idx:]
            elif typo_type == 'replace':
                random_char = random.choice('abcdefghijklmnopqrstuvwxyz')
                word = word[:char_idx] + random_char + word[char_idx+1:]
            elif typo_type == 'swap' and char_idx < len(word)-2:
                word = word[:char_idx] + word[char_idx+1] + word[char_idx] + word[char_idx+2:]
                
            words[idx] = word
            
    return " ".join(words)

# ==============================================================================
# 3. Fungsi Load Dataset (KBBI & WordNet) dan Penyaringan
# ==============================================================================
def load_and_filter_data():
    """
    Mengambil data dari wn-ind-def.tab dan kbbi_v (1).csv
    lalu menyaring (filter) hanya menggunakan data yang bagus.
    """
    print("\n--- Memuat Dataset KBBI dan WordNet ---")
    texts = []
    
    # A. Load WordNet (WN)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    wn_path = os.path.join(base_dir, "../data/wn-ind-def.tab")
    if os.path.exists(wn_path):
        try:
            with open(wn_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        texts.append(parts[2])
            print(f"Berhasil memuat WordNet, total sampel sementara: {len(texts)}")
        except Exception as e:
            print(f"Error membaca WN: {e}")
            
    # B. Load KBBI
    kbbi_path = os.path.join(base_dir, "../data/kbbi_v (1).csv")
    if os.path.exists(kbbi_path):
        try:
            # Gunakan on_bad_lines='skip' atau error_bad_lines=False tergantung versi pandas
            df_kbbi = pd.read_csv(kbbi_path, on_bad_lines='skip', low_memory=False)
            
            # Kita ambil kalimat contoh dan submakna sebagai data teks bahasa Indonesia yang benar
            if 'contoh' in df_kbbi.columns:
                contoh_texts = df_kbbi['contoh'].dropna().tolist()
                texts.extend([str(t).strip() for t in contoh_texts if str(t).strip() != ''])
            
            if 'submakna' in df_kbbi.columns:
                makna_texts = df_kbbi['submakna'].dropna().tolist()
                texts.extend([str(t).strip() for t in makna_texts if str(t).strip() != ''])
                
            print(f"Berhasil memuat KBBI, total sampel tergabung: {len(texts)}")
        except Exception as e:
            print(f"Error membaca KBBI: {e}")

    # ==========================================================================
    # C. Load BIndo / SPECIL Output Dataset (Error Real dari Kaggle)
    # ==========================================================================
    specil_data = []
    data_dir = os.path.join(base_dir, "../data")
    if os.path.exists(data_dir):
        import glob
        # Cari semua file CSV yang berawalan BIndo_output atau bindo_output
        bindo_files = glob.glob(os.path.join(data_dir, "*BIndo_output*.csv"))
        bindo_files.extend(glob.glob(os.path.join(data_dir, "*bindo_output*.csv")))
        bindo_files = list(set(bindo_files))
        
        for bindo_path in bindo_files:
            try:
                df_bindo = pd.read_csv(bindo_path, on_bad_lines='skip', low_memory=False)
                # Cek jika kolom yang dibutuhkan ada
                if 'kalimat_awal' in df_bindo.columns and 'kalimat_salah' in df_bindo.columns:
                    for _, row in df_bindo.iterrows():
                        correct_text = str(row['kalimat_awal']).strip()
                        typo_text = str(row['kalimat_salah']).strip()
                        if correct_text != 'nan' and typo_text != 'nan' and len(correct_text) > 3 and len(typo_text) > 3:
                            # Masukkan kalimat benar sebagai kelas positif (1)
                            specil_data.append({'text': correct_text, 'label': 1})
                            # Masukkan kalimat typo dari dataset sebagai kelas negatif (0)
                            specil_data.append({'text': typo_text, 'label': 0})
                print(f"Berhasil memuat dataset SPECIL: {os.path.basename(bindo_path)}, total data (pasangan) tersimpan: {len(specil_data)//2}")
            except Exception as e:
                print(f"Error membaca {bindo_path}: {e}")

    # ==========================================================================
    # D. MENYARING DATA KBBI & WN
    # ==========================================================================
    print("\n--- Menyaring Data (Filtering) ---")
    # 1. Hapus duplikat
    texts = list(set(texts))
    
    filtered_texts = []
    for t in texts:
        words = t.split()
        word_count = len(words)
        # Filter: Hanya gunakan teks yang panjangnya 4 hingga 30 kata (konteksnya jelas & bagus)
        if 4 <= word_count <= 30 and any(c.isalpha() for c in t):
            filtered_texts.append(t)
            
    # Karena data KBBI & WN bisa sangat besar, kita batasi sampling agar fokus pada kualitas
    MAX_DATA_KBBI = 25000 
    if len(filtered_texts) > MAX_DATA_KBBI:
        random.seed(42)
        filtered_texts = random.sample(filtered_texts, MAX_DATA_KBBI)
        
    print(f"Total data bersih (KBBI/WN) yang akan digunakan: {len(filtered_texts)}")
    
    # ==========================================================================
    # E. Membuat Label & Menggabungkan Semua Data
    # ==========================================================================
    data = []
    for t in filtered_texts:
        # Masukkan kalimat original sebagai kelas positif (1)
        data.append({'text': t, 'label': 1})
        # Buat kalimat typo buatan sebagai kelas negatif (0)
        data.append({'text': generate_typo(t), 'label': 0})
        
    # Jika dataset SPECIL sangat besar (misal 86.000 x 2 = 172.000), kita batasi agar tidak OOM, 
    # namun tetap cukup besar untuk meningkatkan akurasi signifikan (misal maksimal 35000 pasang = 70000 baris)
    if len(specil_data) > 70000:
        print("\nDataset SPECIL sangat besar. Melakukan sampling pada data SPECIL...")
        pairs = []
        for i in range(0, len(specil_data), 2):
            if i+1 < len(specil_data):
                pairs.append((specil_data[i], specil_data[i+1]))
        random.seed(42)
        sampled_pairs = random.sample(pairs, 35000)
        
        for p1, p2 in sampled_pairs:
            data.append(p1)
            data.append(p2)
    else:
        data.extend(specil_data)
        
    print(f"\nTotal Dataset Keseluruhan (Termasuk SPECIL) untuk Training: {len(data)} baris")

    df = pd.DataFrame(data)
    # Acak urutan datanya
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

# ==============================================================================
# 4. Fungsi Evaluasi (Loss, Accuracy, F1, Precision, Recall)
# ==============================================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    # average='binary' karena kita klasifikasi biner (0 dan 1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)

def main():
    # 1. Load dan Filter Data dari KBBI dan WordNet
    df = load_and_filter_data()
    
    if len(df) == 0:
        print("Dataset kosong! Pastikan path ke KBBI dan WordNet benar.")
        return
        
    print("\nContoh Data yang akan ditraining:")
    print(df.head())
    
    # 2. Split Data
    print("\n--- Membagi Data Training dan Validasi ---")
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['text'].tolist(), 
        df['label'].tolist(), 
        test_size=0.15, # 15% untuk evaluasi
        random_state=42
    )
    
    train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
    val_dataset = Dataset.from_dict({'text': val_texts, 'label': val_labels})
    
    # 3. Tokenisasi
    print("\n--- Melakukan Tokenisasi IndoBERT ---")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)
    
    tokenized_train = tokenized_train.remove_columns(["text"])
    tokenized_val = tokenized_val.remove_columns(["text"])
    tokenized_train.set_format("torch")
    tokenized_val.set_format("torch")
    
    # 4. Training Arguments
    output_dir = "./indobert_typo_model"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,              
        per_device_train_batch_size=16,  
        per_device_eval_batch_size=32,   
        learning_rate=3e-5,              
        weight_decay=0.01,
        
        # Pengaturan Evaluasi per Epoch (Sesuai Permintaan)
        eval_strategy="epoch",     
        save_strategy="epoch",           
        logging_strategy="epoch",        
        
        load_best_model_at_end=True,     
        metric_for_best_model="f1",      
        greater_is_better=True,
    )
    
    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # 6. Mulai Training
    print("\n--- Memulai Fine-Tuning IndoBERT ---")
    trainer.train()
    
    # 7. Evaluasi Akhir
    print("\n=======================================================")
    print("HASIL EVALUASI AKHIR PADA VALIDATION SET")
    print("=======================================================")
    eval_results = trainer.evaluate()
    
    print(f"Validation Loss       : {eval_results['eval_loss']:.4f}")
    print(f"Validation Accuracy   : {eval_results['eval_accuracy']:.4f}")
    print(f"Validation F1-Score   : {eval_results['eval_f1']:.4f}")
    print(f"Validation Precision  : {eval_results['eval_precision']:.4f}")
    print(f"Validation Recall     : {eval_results['eval_recall']:.4f}")
    print("=======================================================\n")
    
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model terbaik berhasil disimpan di direktori: {output_dir}")

if __name__ == "__main__":
    main()
