import cv2
import numpy as np
from tensorflow.keras.models import load_model

# MODELİ YÜKLE
model = load_model("emotion_cnn_fer2013_final.keras")

# Duygu etiketleri (FER2013 sırayla)
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# HAAR CASCADE (yüz tespiti için)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# KAMERA AÇ (0 = laptop kameran)
cap = cv2.VideoCapture(0)

# KAMERA KONTROL
if not cap.isOpened():
    print("Kamera açılamadı!")
    exit()

print("Kamera Başladı! Çıkmak için Q tuşuna bas.")

while True:
    # Kameradan görüntü al
    ret, frame = cap.read()
    if not ret:
        print("Görüntü alınamadı. Program durduruluyor.")
        break

    # Gri tona çevir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Yüzleri bul
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
    # --- Yüzü kırp ve modele uygun hale getir ---
   
       face_img = gray[y:y + h, x:x + w]
       face_img = cv2.resize(face_img, (48, 48))     # Eğitirken kullandığın boyut
       face_img = face_img.astype("float32") / 255.0 # Normalize
       face_img = np.expand_dims(face_img, axis=-1)  # (48,48) → (48,48,1)
       face_img = np.expand_dims(face_img, axis=0)   # (48,48,1) → (1,48,48,1)

    # --- Tahmin ---
       probabilities = model.predict(face_img, verbose=0)[0]
       emotion_index = np.argmax(probabilities)
       emotion = emotion_labels[emotion_index]
       confidence = probabilities[emotion_index]  # Güven skoru

    # --- Ekrana yazdır ---
       cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
       cv2.putText(frame, f"{emotion} ({confidence:.2f})", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


    # Son görüntüyü göster
    cv2.imshow("Emotion Detection", frame)

    # Q tuşuna basılırsa programdan çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()
print("Program sonlandırıldı.")
