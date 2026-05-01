from flask import Flask, request, send_file
import cv2
import numpy as np

app = Flask(__name__)

@app.route('/enhance', methods=['POST'])
def enhance():
    file = request.files['image']
    file.save("input.jpg")

    img = cv2.imread("input.jpg")

    # simple enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    final = cv2.merge((l,a,b))
    final = cv2.cvtColor(final, cv2.COLOR_LAB2BGR)

    cv2.imwrite("output.jpg", final)

    return send_file("output.jpg", mimetype='image/jpeg')

import os

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 5000)))
