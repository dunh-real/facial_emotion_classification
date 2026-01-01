import numpy as np
import serial
import cv2
import dlib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization


labels = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'sadness', 'surprise']
DataSerial = serial.Serial('COM10', 115200)


class MyNet:
  def __init__(self):
    self.model = self.build_model()

  def build_model(self):
    model = Sequential()

    model.add(
        Conv2D(
            filters=512,
            kernel_size=(5, 5),
            input_shape=(48, 48, 1),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_1'
        )
    )
    model.add(BatchNormalization(name='batchnorm_1'))
    model.add(
        Conv2D(
            filters=256,
            kernel_size=(5, 5),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_2'
        )
    )
    model.add(BatchNormalization(name='batchnorm_2'))

    model.add(MaxPooling2D(pool_size=(2, 2), name='maxpool2d_1'))
    model.add(Dropout(0.25, name='dropout_1'))

    model.add(
        Conv2D(
            filters=128,
            kernel_size=(3, 3),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_3'
        )
    )
    model.add(BatchNormalization(name='batchnorm_3'))
    model.add(
        Conv2D(
            filters=128,
            kernel_size=(3, 3),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_4'
        )
    )
    model.add(BatchNormalization(name='batchnorm_4'))

    model.add(MaxPooling2D(pool_size=(2, 2), name='maxpool2d_2'))
    model.add(Dropout(0.25, name='dropout_2'))

    model.add(
        Conv2D(
            filters=256,
            kernel_size=(3, 3),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_5'
        )
    )
    model.add(BatchNormalization(name='batchnorm_5'))
    model.add(
        Conv2D(
            filters=512,
            kernel_size=(3, 3),
            activation='elu',
            padding='same',
            kernel_initializer='he_normal',
            name='conv2d_6'
        )
    )
    model.add(BatchNormalization(name='batchnorm_6'))

    model.add(MaxPooling2D(pool_size=(2, 2), name='maxpool2d_3'))
    model.add(Dropout(0.25, name='dropout_3'))

    model.add(Flatten(name='flatten'))

    model.add(
        Dense(
            256,
            activation='elu',
            kernel_initializer='he_normal',
            name='dense_1'
        )
    )
    model.add(BatchNormalization(name='batchnorm_7'))

    model.add(Dropout(0.25, name='dropout_4'))

    model.add(
        Dense(
            7,
            activation='softmax',
            name='out_layer'
        )
    )

    return model


  def compile_model(self):
    self.model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )


  def predict(self, x):
    return self.model.predict(x)

  def load_weights(self, save_path):
    self.model.load_weights(save_path)

  def summary(self):
    return self.model.summary()

def preprocess(frame):
  img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  img = cv2.resize(img, (48, 48))

def detect():
    model = MyNet()
    model.compile_model()
    model.model.load_weights('C:/Users/Admin/pythonProject/venv/DALN.h5')


    #from keras.models import load_model
    #model = load_model('mask_unmask.h5')
    detector = dlib.get_frontal_face_detector()
    cv2.namedWindow("facial emotion detection", cv2.WINDOW_NORMAL)

    cam = cv2.VideoCapture(0)

    while True:
        check, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)
        for rect in faces:
            x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            face_img = cv2.resize(face_img, (48, 48))
            face_img = face_img.reshape(1, 48, 48, 1)
            face_img = face_img/255.0

            result = model.predict(face_img)
            label_id = np.argmax(result)
            predict_label = labels[label_id]
            cv2.putText(frame, predict_label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            data = str(predict_label) + "\r"
            DataSerial.write(data.encode())


        cv2.imshow('facial emotion detection', frame)
        key = cv2.waitKey(1)
        if key == ord("q"):
            break




    cv2.destroyAllWindows()
    cam.release()

if __name__ == "__main__":
    detect()