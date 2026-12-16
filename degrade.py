"""Real-ESRGAN-style two-stage degradation (blur, resize, noise, JPEG), with extra weight on
JPEG blocks and over-sharpening, which is what small covers on the web look like.
Ideas from Real-ESRGAN (BSD-3-Clause); this is a reimplementation in OpenCV, not its code."""
import cv2
import numpy as np

INTERP = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]


def _blur(img, rng, smax):
    k = int(rng.choice([3, 5, 7, 9, 11, 13]))
    sx, sy = rng.uniform(0.2, smax, 2)
    if rng.random() < 0.5:
        sy = sx
    theta = rng.uniform(0, np.pi)
    ax = np.arange(k) - k // 2
    xx, yy = np.meshgrid(ax, ax)
    c, s = np.cos(theta), np.sin(theta)
    u, v = c * xx + s * yy, -s * xx + c * yy
    beta = rng.uniform(0.5, 4) if rng.random() < 0.3 else 2.0  # generalized gaussian sometimes
    ker = np.exp(-0.5 * (np.abs(u / sx) ** beta + np.abs(v / sy) ** beta))
    return cv2.filter2D(img, -1, (ker / ker.sum()).astype(np.float32), borderType=cv2.BORDER_REFLECT)


def _noise(img, rng, gmax, pscale):
    if rng.random() < 0.6:
        sigma = rng.uniform(1, gmax) / 255
        shape = img.shape[:2] + (1,) if rng.random() < 0.4 else img.shape
        return img + rng.normal(0, sigma, shape).astype(np.float32)
    vals = 10 ** rng.uniform(2, 3.5) / pscale
    return rng.poisson(np.clip(img, 0, 1) * vals).astype(np.float32) / vals


def _jpeg(img, rng, qlo, qhi):
    q = int(qlo + (qhi - qlo) * rng.random() ** 1.5)  # skewed towards low quality
    ok, buf = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255


def _sharpen(img, rng):
    amount = rng.uniform(0.5, 2.5)
    soft = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.0))
    return img + amount * (img - soft)  # halos and ringing around type, like an over-eager CMS


def degrade(hr, rng, scale=4):
    """hr: float32 HxWx3 in [0,1] (BGR or RGB, either works), H and W divisible by scale. Returns float32 LR."""
    h, w = hr.shape[:2]
    img = hr
    # stage 1
    if rng.random() < 0.9:
        img = _blur(img, rng, 3.0)
    r = rng.random()
    f = rng.uniform(1, 1.5) if r < 0.2 else rng.uniform(0.3, 1) if r < 0.9 else 1.0
    if f != 1.0:
        img = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=int(rng.choice(INTERP)))
    if rng.random() < 0.7:
        img = _noise(img, rng, 20, 1)
    img = _jpeg(img, rng, 30, 95)
    # stage 2
    if rng.random() < 0.6:
        img = _blur(img, rng, 1.5)
    img = cv2.resize(img, (w // scale, h // scale), interpolation=int(rng.choice(INTERP)))
    if rng.random() < 0.4:
        img = _noise(img, rng, 15, 2)
    if rng.random() < 0.35:
        img = _sharpen(img, rng)
    img = _jpeg(img, rng, 30, 90)
    return np.clip(img, 0, 1).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    hr = np.random.default_rng(1).random((256, 192, 3), dtype=np.float32)
    for _ in range(50):
        lr = degrade(hr, rng)
        assert lr.shape == (64, 48, 3) and lr.dtype == np.float32 and 0 <= lr.min() and lr.max() <= 1
    print("ok")
