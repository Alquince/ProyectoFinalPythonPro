import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import unicodedata

np.set_printoptions(suppress=True)


def normalizar_etiqueta(txt: str) -> str:
    """
    Quita tildes/acentos, limpia espacios y pasa a minúsculas.
    Así evitamos problemas tipo: 'PLÁSTICO' vs 'Plastico'
    """
    txt = txt.strip()
    txt = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode("ascii")
    txt = " ".join(txt.split())  # quita espacios dobles
    return txt.lower()


model = tf.keras.models.load_model("keras_model.h5", compile=False)

class_names = open("labels_clean.txt", "r", encoding="utf-8").readlines()

data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# CAMBIAR IMAGEN
image_path = "Plastico/plastic.jpg"

image = Image.open(image_path).convert("RGB")
size = (224, 224)
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
image_array = np.asarray(image)


normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
data[0] = normalized_image_array

prediction = model.predict(data)
index = np.argmax(prediction)

raw_class_name = class_names[index].strip()
raw_class_name = raw_class_name.split(" ", 1)[-1]

class_key = normalizar_etiqueta(raw_class_name)

confidence_score = prediction[0][index]

print("🧠 Objeto detectado:", raw_class_name)
print("📊 Confianza:", round(confidence_score * 100, 2), "%")


mensajes = {
    "plastico": "♻️  Va en la canasta de PLÁSTICO",
    "vidrio": "🍾 Va en la canasta de VIDRIO",
    "papel y carton": "📦 Va en la canasta de PAPEL Y CARTÓN",
    "metal": "🥫 Va en la canasta de METAL",
    "organico": "🌱 Va en la canasta de ORGÁNICOS",
    "no reciclable": "🗑️ Va en la canasta de NO RECICLABLES"
}

if class_key in mensajes:
    print("✅ Resultado:", mensajes[class_key])
else:
    print("⚠️ Categoría no reconocida")
    print("🔎 Etiqueta normalizada detectada:", class_key)
    print("🔎 Claves disponibles:", list(mensajes.keys()))
