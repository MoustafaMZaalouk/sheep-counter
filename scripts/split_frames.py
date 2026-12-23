import cv2

for name in ['d100', 'd70', 'd40']:
    try:
        f = cv2.imread('/tmp/%s.png' % name)
    except Exception:
        continue
    if f is None:
        continue
    h, w = f.shape[:2]
    big = cv2.resize(f, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite('/tmp/%s_L.png' % name, big[:, :w])
    cv2.imwrite('/tmp/%s_R.png' % name, big[:, w:])
    print(name, w, h)
