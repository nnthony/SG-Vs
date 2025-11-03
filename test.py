import cv2
import numpy as np
import onnxruntime as ort
import os

ONNX_PATH = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\kaggle\working\runs\detect\train\weights\best.onnx"
IMG_PATH  = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\img\entrada\img5.jpg"  # pon aquí una de las que ya probaste
IMG_SIZE  = 640

sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

def letterbox(img, new_size=640, color=(114,114,114)):
    h, w = img.shape[:2]
    s = min(new_size/h, new_size/w)
    nh, nw = int(round(h*s)), int(round(w*s))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top = (new_size - nh)//2
    left = (new_size - nw)//2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, s, left, top

img0 = cv2.imread(IMG_PATH)
h0, w0 = img0.shape[:2]
img_lb, scale, pad_x, pad_y = letterbox(img0, IMG_SIZE)
img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
img_in = img_rgb.astype(np.float32) / 255.0
img_in = np.transpose(img_in, (2,0,1))[None, ...]   # 1x3x640x640

preds = sess.run([out_name], {inp_name: img_in})[0][0]   # (300, 6)

print("=== 10 primeras filas crudas ===")
for i in range(10):
    print(i, preds[i].tolist())
print("max abs de las 4 primeras columnas:",
      float(np.max(np.abs(preds[:,:4]))))

# ----------------------------
# intento de dibujo "inteligente"
# ----------------------------
img_draw = img0.copy()
detected = 0

for det in preds:
    a, b, c, d, conf, cls_id = det.tolist()
    if conf < 0.25:
        continue

    # 1) ¿son todos <=1? -> normalizado
    norm = max(abs(a),abs(b),abs(c),abs(d)) <= 1.1

    if norm:
        a *= IMG_SIZE; b *= IMG_SIZE; c *= IMG_SIZE; d *= IMG_SIZE

    # CASO 1: (x1, y1, x2, y2)
    x1, y1, x2, y2 = a, b, c, d

    # si parece al revés (y1, x1, y2, x2)
    if x2 < x1 and y2 > y1:
        x1, y1, x2, y2 = b, a, d, c
    # si sigue raro y parece centro-ancho
    if x2 < x1 or y2 < y1:
        # probamos como (cx, cy, w, h)
        cx, cy, w, h = a, b, c, d
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2

    # quitar padding y escalar
    x1 -= pad_x; x2 -= pad_x
    y1 -= pad_y; y2 -= pad_y
    x1 /= scale; x2 /= scale
    y1 /= scale; y2 /= scale

    # clip
    x1 = max(0, min(w0-1, x1))
    y1 = max(0, min(h0-1, y1))
    x2 = max(0, min(w0-1, x2))
    y2 = max(0, min(h0-1, y2))

    if (x2 - x1) < 3 or (y2 - y1) < 3:
        continue

    cv2.rectangle(img_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
    txt = f"gun {conf:.2f}"
    cv2.putText(img_draw, txt, (int(x1), max(15, int(y1)-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    detected += 1

print("dibujadas:", detected)
out_path = os.path.join(os.path.dirname(IMG_PATH), "debug_out.jpg")
cv2.imwrite(out_path, img_draw)
print("guardado en:", out_path)
