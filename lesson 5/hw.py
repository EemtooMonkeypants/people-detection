import cv2

img = cv2.imread('people.png')
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
boxes,weights = hog.detectMultiScale(gray,winStride=(4,4),padding=(8,8),scale=1.05)
for (x,y,w,h) in boxes:
    cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),3)
cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()