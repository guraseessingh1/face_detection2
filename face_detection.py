import cv2
camera_capture = cv2.VideoCapture(0)#video capture is a class that loads video capuring recsorces
haarcascade_file = "haarcascade_frontalface_default.xml"

#loading pre trained face detection clasifiers
face_clasifier = cv2.CascadeClassifier(haarcascade_file)

if not camera_capture.isOpened():
    print("The video could not be found")
    exit() 

while True:
    status,frame = camera_capture.read()#status stores either true if there is a frame or false if there is no frame to read
    if status == False:
        print("The video has ended")
        break

    #converting your frame into greyscale. Haar cascade only works for greyscale images
    grey_image = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    #detecting all the faces in the image. Faces is a list
    faces = face_clasifier.detectMultiScale(grey_image,1.1,4)#gets x coordinate, y coordinate,width,height of the all the faces detected
    #print(faces)
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,0))

        
    cv2.imshow("camera",frame)

    keycode = cv2.waitKey(15)#space key for closing the camera  
    print(keycode)
    if keycode == 32: 
        print("you have closed the camrera recording")
        break

camera_capture.release() 
cv2.destroyAllWindows()


