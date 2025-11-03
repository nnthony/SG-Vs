import os
import glob
import cv2
import numpy as np
import onnxruntime as ort

# === CONFIG ===
ONNX_PATH = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\kaggle\working\runs\detect\train\weights\best.onnx"
IMGS_DIR = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\img\entrada"   # carpeta con tus JPG/PNG de prueba
OUT_DIR  = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\img\salida"    # carpeta de salida
IMG_SIZE = 640
CONF_THRESH = 0.25
NMS_THRESH = 0.45
CLASSES = ["gun"]   # cambia si tienes más
# =====================

os.makedirs(OUT_DIR, exist_ok=True)

sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

def letterbox(img, new_size=640, color=(114,114,114)):
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top = (new_size - nh) // 2
    left = (new_size - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, scale, left, top

# cargar imágenes
imgs = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    imgs.extend(glob.glob(os.path.join(IMGS_DIR, ext)))

for img_path in imgs:
    img0 = cv2.imread(img_path)
    if img0 is None:
        print("no pude leer", img_path)
        continue

    h0, w0 = img0.shape[:2]

    # 1) preproc igual que yolo
    img_lb, scale, pad_x, pad_y = letterbox(img0, IMG_SIZE)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_in = img_rgb.astype(np.float32) / 255.0
    img_in = np.transpose(img_in, (2, 0, 1))[None, ...]  # 1x3x640x640

    # 2) inferencia
    preds = sess.run([out_name], {inp_name: img_in})[0][0]  # (300, 6)

    boxes, scores, class_ids = [], [], []

    for det in preds:
        x1, y1, x2, y2, conf, cls_id = det.tolist()

        if conf < CONF_THRESH:
            continue

        # 👇 AJUSTE IMPORTANTE:
        # vienen en el espacio 640x640 *con padding*
        # ⇒ quitamos padding
        x1 -= pad_x
        x2 -= pad_x
        y1 -= pad_y
        y2 -= pad_y

        # ⇒ desescalar al tamaño original
        x1 /= scale
        x2 /= scale
        y1 /= scale
        y2 /= scale

        # ⇒ clip
        x1 = max(0, min(w0 - 1, x1))
        y1 = max(0, min(h0 - 1, y1))
        x2 = max(0, min(w0 - 1, x2))
        y2 = max(0, min(h0 - 1, y2))

        if x2 - x1 < 2 or y2 - y1 < 2:
            continue

        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        scores.append(float(conf))
        class_ids.append(int(cls_id))

    # 3) NMS
    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, NMS_THRESH)

    img_draw = img0.copy()
    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w_box, h_box = boxes[i]
            label = CLASSES[class_ids[i]] if class_ids[i] < len(CLASSES) else str(class_ids[i])
            cv2.rectangle(img_draw, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
            cv2.putText(img_draw, f"{label} {scores[i]:.2f}",
                        (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)

    out_path = os.path.join(OUT_DIR, os.path.basename(img_path))
    cv2.imwrite(out_path, img_draw)
    print("guardado:", out_path)

print("listo ✅ revisa", OUT_DIR)