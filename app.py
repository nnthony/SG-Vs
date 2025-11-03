import cv2
import numpy as np
import onnxruntime as ort

ONNX_PATH = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\kaggle\working\runs\detect\train\weights\best.onnx"
VIDEO_PATH = r"C:\Users\HP\anaconda3\codigos\Sistema_Seguridad\video.mp4"  
IMG_SIZE = 640
CONF_THRESH = 0.25
NMS_THRESH = 0.45

# si tienes 1 sola clase puedes ponerla aquí
CLASSES = ["gun"]   # opcional
#sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
sess = ort.InferenceSession(ONNX_PATH, providers=["DmlExecutionProvider"])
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

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("no pude abrir el video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h0, w0 = frame.shape[:2]

    # preproc
    img_lb, scale, pad_x, pad_y = letterbox(frame, IMG_SIZE)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_in = img_rgb.astype(np.float32) / 255.0
    img_in = np.transpose(img_in, (2, 0, 1))[None, ...]

    # inferencia
    preds = sess.run([out_name], {inp_name: img_in})[0][0]  # (300, 6)

    boxes, scores, class_ids = [], [], []
    for det in preds:
        x1, y1, x2, y2, conf, cls_id = det.tolist()
        if conf < CONF_THRESH:
            continue

        # vienen en 640x640 con pad
        x1 -= pad_x; x2 -= pad_x
        y1 -= pad_y; y2 -= pad_y

        x1 /= scale; x2 /= scale
        y1 /= scale; y2 /= scale

        x1 = max(0, min(w0 - 1, x1))
        y1 = max(0, min(h0 - 1, y1))
        x2 = max(0, min(w0 - 1, x2))
        y2 = max(0, min(h0 - 1, y2))

        if x2 - x1 < 2 or y2 - y1 < 2:
            continue

        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        scores.append(float(conf))
        class_ids.append(int(cls_id))

    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, NMS_THRESH)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w_box, h_box = boxes[i]
            label = CLASSES[class_ids[i]] if class_ids[i] < len(CLASSES) else str(class_ids[i])
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {scores[i]:.2f}",
                        (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)

    cv2.imshow("Sistema de Detección", frame)
    #if frame_id % 3 == 0:
      #  cv2.imshow("det", frame)


    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()