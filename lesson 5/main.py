import cv2
import numpy as np

# dots = cv2.imread('dots.jpg',cv2.IMREAD_COLOR)
# grey = cv2.cvtColor(dots,cv2.COLOR_BGR2GRAY)
# greyblur = cv2.blur(grey,(3,3))
# detected_circles = cv2.HoughCircles(greyblur,cv2.HOUGH_GRADIENT,1,20,param1=50,param2=30,minRadius=1,maxRadius=40)

# if detected_circles is not None:
#     detected_circles = np.uint16(np.around(detected_circles))
#     for pt in detected_circles[0,:]:
#         a,b,r = pt[0],pt[1],pt[2]
#         cv2.circle(dots,(a,b),r,(0,255,0),2)
#         cv2.circle(dots,(a,b),1,(0,0,255),3)
#         cv2.imshow('detected circles',dots)
#         cv2.waitKey(0)
# cv2.destroyAllWindows()

#count the number of circles in the image
img = cv2.imread('people.webp',0)
params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 100
#set circularity filtering parameters
params.filterByCircularity = True
params.minCircularity = 0.2
#set convexity filtering parameters
params.filterByConvexity = True
params.minConvexity = 0.9
#set inertia filtering parameters
params.filterByInertia = True
params.minInertiaRatio=0.01
detector = cv2.SimpleBlobDetector_create(params)
keypoints = detector.detect(img)
blank = np.zeros((1,1))
blobs = cv2.drawKeypoints(img,keypoints,blank,(0,0,255),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
numberofblobs = len(keypoints)
text = 'number of circular blobs:'+str(len(keypoints))
cv2.putText(blobs,text,(20,550),cv2.FONT_HERSHEY_SIMPLEX,1,(0,100,255),2)
cv2.imshow('image',blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()

