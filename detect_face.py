import cv2

# charger le modèle
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ouvrir la webcam
cap = cv2.VideoCapture(0)

while True:

    # lire l'image de la webcam
    ret, frame = cap.read()

    # convertir en gris
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # détecter les visages
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # dessiner les rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    # afficher la webcam
    cv2.imshow("Detection de visage", frame)

    # quitter avec la touche q
    if cv2.waitKey(1) & 0xFF == ord('r'):
        break

cap.release()
cv2.destroyAllWindows()