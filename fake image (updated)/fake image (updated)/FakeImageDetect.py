from tkinter import *
import tkinter
from tkinter import filedialog, messagebox
import numpy as np
import os
import cv2
from keras.models import Sequential, model_from_json
from keras.layers import Convolution2D, MaxPooling2D, Flatten, Dense, Activation, BatchNormalization
import imutils

main = tkinter.Tk()
main.title("Fake Image Identification")
main.geometry("600x500")

global filename
loaded_model = None

def get_pixel(img, center, x, y):
    try:
        return 1 if img[x, y] >= center else 0
    except IndexError:
        return 0

def lbp_calculated_pixel(img, x, y):
    center = img[x, y]
    val_ar = [
        get_pixel(img, center, x - 1, y + 1),
        get_pixel(img, center, x, y + 1),
        get_pixel(img, center, x + 1, y + 1),
        get_pixel(img, center, x + 1, y),
        get_pixel(img, center, x + 1, y - 1),
        get_pixel(img, center, x, y - 1),
        get_pixel(img, center, x - 1, y - 1),
        get_pixel(img, center, x - 1, y)
    ]
    power_val = [1, 2, 4, 8, 16, 32, 64, 128]
    return sum(val * power for val, power in zip(val_ar, power_val))

def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir="testimages")
    if filename:
        messagebox.showinfo("File Information", "Image file loaded successfully.")

def generateModel():
    global loaded_model
    try:
        if os.path.exists('model.json') and os.path.exists('model.weights.h5'):
            print("Loading model from disk...")
            with open('model.json', "r") as json_file:
                loaded_model_json = json_file.read()
                loaded_model = model_from_json(loaded_model_json)
            loaded_model.load_weights("model.weights.h5")
            print(loaded_model.summary())
            messagebox.showinfo("Model Loaded", "CNN Model loaded from saved files.")
        else:
            print("Training new model...")
            classifier = Sequential()
            classifier.add(Convolution2D(32, (3, 3), input_shape=(48, 48, 1)))
            classifier.add(BatchNormalization())
            classifier.add(Activation("relu"))
            classifier.add(Convolution2D(32, (3, 3)))
            classifier.add(BatchNormalization())
            classifier.add(Activation("relu"))
            classifier.add(MaxPooling2D(pool_size=(2, 2)))
            classifier.add(Flatten())
            classifier.add(Dense(128))
            classifier.add(BatchNormalization())
            classifier.add(Activation("relu"))
            classifier.add(Dense(2))
            classifier.add(BatchNormalization())
            classifier.add(Activation("softmax"))
            classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

            files, labels = [], []
            for category, label in [('Fake', [1, 0]), ('Real', [0, 1])]:
                path = os.path.join('LBP/train', category)
                if not os.path.exists(path):
                    print(f"Directory not found: {path}")
                    continue
                for root, _, imgs in os.walk(path):
                    for img in imgs:
                        files.append(os.path.join(path, img))
                        labels.append(label)

            if not files:
                messagebox.showerror("Training Error", "No training images found in LBP/train/Fake and Real folders.")
                return

            X = np.ndarray(shape=(len(files), 48, 48, 1), dtype=np.float32)
            Y = np.ndarray(shape=(len(files), 2), dtype=np.float32)

            for i in range(len(files)):
                img = cv2.imread(files[i])
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, (48, 48))
                img = img.astype('float32') / 255.0
                img = img.reshape((48, 48, 1))
                X[i] = img
                Y[i] = labels[i]

            classifier.fit(X, Y, epochs=15, batch_size=8, verbose=1)
            classifier.save_weights('model.weights.h5')
            with open("model.json", "w") as json_file:
                json_file.write(classifier.to_json())

            loaded_model = classifier
            print("Model trained and saved.")
            messagebox.showinfo("Model Generated", "CNN Model trained and saved successfully.")
    except Exception as e:
        print("Error during model generation:", str(e))
        messagebox.showerror("Error", f"Model generation failed: {str(e)}")

def classify():
    global loaded_model
    if loaded_model is None:
        messagebox.showerror("Error", "Model not loaded. Please generate or load the model first.")
        return

    name = os.path.basename(filename)
    img_bgr = cv2.imread(filename)
    height, width, _ = img_bgr.shape
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_lbp = np.zeros((height, width, 3), np.uint8)

    for i in range(1, height-1):
        for j in range(1, width-1):
            lbp_val = lbp_calculated_pixel(img_gray, i, j)
            img_lbp[i, j] = (lbp_val, lbp_val, lbp_val)

    lbp_path = 'testimages/lbp_' + name
    cv2.imwrite(lbp_path, img_lbp)

    img = cv2.imread(lbp_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (48, 48))
    img = img.astype('float32') / 255.0
    img = img.reshape(1, 48, 48, 1)

    preds = loaded_model.predict(img)
    predict = np.argmax(preds)
    print("Prediction probabilities:", preds)
    print("Predicted index:", predict)

    msg = "Image Contains Real Face" if predict == 1 else "Image Contains Fake Face"

    display = cv2.imread(filename)
    output = imutils.resize(display.copy(), width=400)
    cv2.putText(output, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Predicted Image Result", output)

    lbp_display = cv2.imread(lbp_path)
    lbp_output = imutils.resize(lbp_display.copy(), width=400)
    os.remove(lbp_path)
    cv2.imshow("LBP Image", lbp_output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def exit_app():
    main.destroy()

# GUI Layout
font = ('times', 16, 'bold')
title = Label(main, text='Fake Image Identification', justify=LEFT, bg='lavender blush', fg='DarkOrchid1', font=font, height=3, width=120)
title.pack()

font1 = ('times', 14, 'bold')
Button(main, text="Generate image Train & Test Model", command=generateModel, font=font1).place(x=200, y=100)
Button(main, text="Upload Test Image", command=upload, font=font1).place(x=200, y=150)
Button(main, text="Classify Picture In Image", command=classify, font=font1).place(x=200, y=200)
Button(main, text="Exit", command=exit_app, font=font1).place(x=200, y=250)

main.config(bg='light coral')
main.mainloop()
