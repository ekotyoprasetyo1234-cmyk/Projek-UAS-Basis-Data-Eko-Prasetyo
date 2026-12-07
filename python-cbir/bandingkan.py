import cv2
import numpy as np

def ekstrak(path):
    img = cv2.resize(cv2.imread(path), (256, 256))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
    return hist / hist.sum()

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

f1 = ekstrak("gambar1.jpg")
f2 = ekstrak("gambar2.jpg")
print(f"Skor kemiripan gambar1 vs gambar2: {cosine(f1, f2):.4f} ({cosine(f1, f2)*100:.2f}%)")
print(f"Skor kemiripan gambar1 vs dirinya sendiri: {cosine(f1, f1):.4f}")
