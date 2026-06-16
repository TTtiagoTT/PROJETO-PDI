# -*- coding: utf-8 -*-

# =============================================================================
# COMO RODAR (Mac e Windows)
#
# PASSO 1 — Instale o Python 3.11
#
#   Mac:     brew install python@3.11
#   Windows: https://www.python.org/downloads/release/python-3119/
#            (marque "Add Python to PATH" na instalação)
#
# PASSO 2 — Crie e ative o ambiente virtual
#
#   Mac:     python3.11 -m venv venv && source venv/bin/activate
#   Windows: py -3.11 -m venv venv && venv\Scripts\activate
#
# PASSO 3 — Instale as dependências
#
#   pip install tensorflow==2.13.0 opencv-python pillow scikit-image scipy kagglehub
#
# PASSO 4 — Rode
#
#   python nome_do_arquivo.py
#
# ATENÇÃO: se a câmera não abrir, troque VideoCapture(1) por VideoCapture(0)
#
# =============================================================================

import os, random
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy import ndimage as ndi
import kagglehub

import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
from PIL import Image, ImageTk

#==========================================
# configuracao DOS DADOS
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
IMG_SIZE = 96  
BATCH = 32
ALVOS = ["Apple", "Banana", "Grape", "Mango", "Strawberry"]

print("TensorFlow:", tf.__version__)
print("Baixando/Verificando dataset via Kagglehub...")

#nome do dataset no Kaggle
DATASET_ID = "utkarshsaxenadn/fruits-classification"

#tenta localizar o dataset
DOWNLOAD_PATH = kagglehub.dataset_download(DATASET_ID)

#funcao para procurar as pastas de treino e validação
def achar_raiz_dataset(base_path):
    for root, dirs, _ in os.walk(base_path):
        dirs_lower = [d.lower() for d in dirs]
        if "train" in dirs_lower:
            real_train = dirs[dirs_lower.index("train")]
            real_val = None
            for v_opt in ["valid", "validation", "test"]:
                if v_opt in dirs_lower:
                    real_val = dirs[dirs_lower.index(v_opt)]
                    break
            if real_train and real_val:
                return root, real_train, real_val
    return None, None, None

raiz, pasta_treino, pasta_val = achar_raiz_dataset(DOWNLOAD_PATH)

if not raiz:
    print("\n[aviso] o cache atual esta vazio ou corrompido, forçando download de novo...")
    try:
        # Força o kagglehub a ignorar o cache e baixar novamente
        DOWNLOAD_PATH = kagglehub.dataset_download(DATASET_ID, force_download=True)
        raiz, pasta_treino, pasta_val = achar_raiz_dataset(DOWNLOAD_PATH)
    except Exception as e:
        print(f"erro ao tentar baixar novamente: {e}")

if not raiz:
    print(f"\nERRO FATAL: No foi possível obter os arquivos em: {DOWNLOAD_PATH}")
    print("Por favor, verifique a sua conexão à internet e tente rodar o script novamente.")
    exit()

TRAIN_DIR = os.path.join(raiz, pasta_treino)
VAL_DIR   = os.path.join(raiz, pasta_val)

print(f"-> Dataset mapeado com sucesso em: {raiz}")
print(f"   -> Pasta de Treino: {pasta_treino}")
print(f"   -> Pasta de Validação: {pasta_val}")
print("Carregando datasets diretamente para a memória...")

# Carrega direto da origem filtrando apenas as 5 frutas desejadas
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, label_mode="int",
    class_names=ALVOS
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, label_mode="int",
    class_names=ALVOS
)

CLASSES = train_ds.class_names

#==========================================
# modelo de ia
data_aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False  

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_aug(inputs)
x = preprocess_input(x)              
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
model = Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
es = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True, monitor="val_accuracy")

print("\n--- Treinando o Modelo ---")
model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[es])

#==========================================
# pdi
def segmenta(img_bgr):
    img_blur = cv2.GaussianBlur(img_bgr, (7, 7), 0)
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1] 
    _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3) 
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)   
    return mask

def conta_e_segmenta_itens(mask, area_min=4000, min_dist=20):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    coords = peak_local_max(dist, min_distance=min_dist, labels=mask) 
    picos = np.zeros(dist.shape, dtype=bool)
    picos[tuple(coords.T)] = True
    markers, _ = ndi.label(picos)
    labels = watershed(-dist, markers, mask=mask)    
    validos = [i for i in np.unique(labels) if i != 0 and (labels == i).sum() > area_min]
    return labels, validos

def classifica_recorte(cena_bgr, mask_item):
    ys, xs = np.where(mask_item)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    recorte = cena_bgr[y0:y1+1, x0:x1+1].copy()
    mascara_recorte = mask_item[y0:y1+1, x0:x1+1]
    recorte[~mascara_recorte] = [255, 255, 255] 
    rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE)).astype("float32")
    prob = model.predict(rgb[None, ...], verbose=0)[0]
    return CLASSES[prob.argmax()], float(prob.max()), (x0, y0, x1, y1)

def processa_cena(cena_bgr):
    mask = segmenta(cena_bgr)
    labels, validos = conta_e_segmenta_itens(mask)
    
    melhor_deteccao = None
    maior_confianca = 0.0
    
    print("-" * 30) 
    for lab in validos:
        item_mask = (labels == lab)
        classe, conf, bbox = classifica_recorte(cena_bgr, item_mask)
        print(f"[DEBUG VISTA] Avaliando: {classe:<10} | Certeza: {conf*100:5.1f}%")
        
        #guarda  a predição com a maior certeza absoluta da tela
        if conf > maior_confianca:
            maior_confianca = conf
            melhor_deteccao = {"classe": classe, "conf": conf, "bbox": bbox}
            
    deteccoes = []
    #so valida a melhor fruta se ela passar do filtro minimo de 75%
    if melhor_deteccao and maior_confianca > 0.75:
        print(f"[DEBUG FINAL] Escolhida como única: {melhor_deteccao['classe']} ({maior_confianca*100:.1f}%)")
        deteccoes.append(melhor_deteccao)
    elif melhor_deteccao:
        print(f"   -> Descartada por segurança (Confiança {maior_confianca*100:.1f}% abaixo de 75%)")
        
    return deteccoes, mask

PRECOS = {"Apple": 1.50, "Banana": 0.80, "Grape": 4.50, "Mango": 3.00, "Strawberry": 5.00}

#==========================================
# interface grafica(TKINTER)
class CheckoutUI:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1100x600")
        
        self.cap = cv2.VideoCapture(0) 
        
        self.main_frame = tk.Frame(window)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.video_frame = tk.Frame(self.main_frame)
        self.video_frame.pack(side=tk.LEFT, padx=10, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(self.video_frame, width=640, height=480, bg="black")
        self.canvas.pack()
        self.btn_scan = tk.Button(self.video_frame, text="📸 Escanear Fruta na Área Verde", 
                                  command=self.escanear, font=("Arial", 14, "bold"), 
                                  bg="#4CAF50", fg="black", pady=10)
        self.btn_scan.pack(pady=10, fill=tk.X)
        self.cart_frame = tk.Frame(self.main_frame, width=400)
        self.cart_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)
        tk.Label(self.cart_frame, text="🛒 Carrinho de Compras", font=("Arial", 16, "bold")).pack(pady=10)
        cols = ("Produto", "Qtd", "Unitário", "Subtotal")
        self.tree = ttk.Treeview(self.cart_frame, columns=cols, show="headings", height=15)
        for col in cols: self.tree.heading(col, text=col)
        self.tree.column("Produto", width=120, anchor=tk.W)
        self.tree.column("Qtd", width=50, anchor=tk.CENTER)
        self.tree.column("Unitário", width=80, anchor=tk.CENTER)
        self.tree.column("Subtotal", width=80, anchor=tk.CENTER)
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.btn_remover = tk.Button(self.cart_frame, text="🗑️ Excluir Selecionado", command=self.remover_item)
        self.btn_remover.pack(fill=tk.X, pady=5)
        self.btn_editar = tk.Button(self.cart_frame, text="✏️ Editar Preço do Selecionado", command=self.editar_preco)
        self.btn_editar.pack(fill=tk.X, pady=5)
        self.lbl_total = tk.Label(self.cart_frame, text="TOTAL: R$ 0.00", font=("Arial", 18, "bold"), fg="#D32F2F")
        self.lbl_total.pack(pady=20)
        self.carrinho = {} 
        self.current_frame = None
        self.roi_x0 = self.roi_y0 = self.roi_x1 = self.roi_y1 = 0
        self.atualizar_video()

    def atualizar_video(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1) 
            frame = cv2.resize(frame, (640, 480))
            self.current_frame = frame.copy()
            h, w = frame.shape[:2]
            self.roi_x0, self.roi_y0 = int(w*0.3), int(h*0.2)
            self.roi_x1, self.roi_y1 = int(w*0.7), int(h*0.8)
            cv2.rectangle(frame, (self.roi_x0, self.roi_y0), (self.roi_x1, self.roi_y1), (0, 255, 0), 2)
            cv2.putText(frame, "Mostre a fruta AQUI", (self.roi_x0, self.roi_y0 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(cv_img)
            self.photo = ImageTk.PhotoImage(image=pil_img)
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        self.window.after(15, self.atualizar_video)

    def escanear(self):
        if self.current_frame is None: return
        roi_bgr = self.current_frame[self.roi_y0:self.roi_y1, self.roi_x0:self.roi_x1]
        try:
            deteccoes, mask = processa_cena(roi_bgr)
        except Exception as e:
            messagebox.showerror("Erro", f"Falha no processamento:\n{str(e)}")
            return
        if not deteccoes:
            messagebox.showinfo("Aviso", "Nenhuma fruta identificada na área verde com precisão suficiente.")
            return
        for d in deteccoes:
            prod = d["classe"]
            self.carrinho[prod] = self.carrinho.get(prod, 0) + 1
        self.atualizar_tabela()

    def remover_item(self):
        selecionado = self.tree.selection()
        if notGrid := not selecionado: return
        item = self.tree.item(selecionado[0])
        produto = item['values'][0]
        if produto in self.carrinho:
            del self.carrinho[produto]
            self.atualizar_tabela()

    def editar_preco(self):
        selecionado = self.tree.selection()
        if not selecionado: return
        item = self.tree.item(selecionado[0])
        produto = item['values'][0]
        novo_preco = simpledialog.askfloat("Editar Preço", f"Novo valor (R$) para {produto}:", initialvalue=PRECOS.get(produto, 0.0))
        if novo_preco is not None:
            PRECOS[produto] = novo_preco
            self.atualizar_tabela()

    def atualizar_tabela(self):
        for i in self.tree.get_children(): self.tree.delete(i)
        total = 0.0
        for produto, qtd in self.carrinho.items():
            preco_un = PRECOS.get(produto, 0.0)
            subtotal = qtd * preco_un
            total += subtotal
            self.tree.insert("", tk.END, values=(produto, qtd, f"R$ {preco_un:.2f}", f"R$ {subtotal:.2f}"))
        self.lbl_total.config(text=f"TOTAL: R$ {total:.2f}")

    def __del__(self):
        if hasattr(self, 'cap') and self.cap.isOpened(): self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Tutorial Rápido", "1. Posicione a fruta no QUADRADO VERDE.\n2. Utilize fundo neutro.\n3. Clique em Escanear!")
    root.deiconify() 
    app = CheckoutUI(root, "PDV Frutas - Otimizado Única Fruta")
    root.mainloop()