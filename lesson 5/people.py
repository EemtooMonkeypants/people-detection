import cv2

# # Load the image
# img = cv2.imread('people.jpg')

# # Convert image to grayscale (Haar Cascade works better with gray images)
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # Load the pre-trained Haar Cascade for full body detection
# body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')

# # Detect people in the image
# bodies = body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))

# # Draw rectangles around detected people
# for (x, y, w, h) in bodies:
#     cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

# # Show count
# text = f"People detected: {len(bodies)}"
# cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

# # Show the result
# cv2.imshow("Haar Cascade - People Detection", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

img = cv2.imread('ppl.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray)
print(len(faces))
for (x,y,w,h) in faces:
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()