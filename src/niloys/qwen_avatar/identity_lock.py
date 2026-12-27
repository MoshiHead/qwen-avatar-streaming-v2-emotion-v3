"""Identity lock: one person for all six emotions (training targets of the emotion renderers).

Why (2026-12-27). Live, an emotion change looked like another face being put over the avatar. The renderer drew exactly what it had
been taught: the emotion clips do NOT show one identity. With the smile removed (the clip's own face driven by a neutral motion) the
happy clips are a different man (ArcFace cosine to ref.jpeg 0.48; neutral clips 0.93). Stage A trains `ref.jpeg + motion -> that frame`,
so the motion latent became a switch for the face, and B1 / B2 copied it. With the SAME motion the untouched IMTalker renderer keeps
the person (happy 0.80, stage A 0.53) but draws sad / angry / disgust too weakly, so going back to it is no solution either.

What. Both frames below show the same motion, so they differ only in who the person is and how strongly the expression is drawn:

    base   untouched IMTalker renderer, ref.jpeg + motion      the right person, weak brows and creases
    expr   the emotional frame (dataset clip / stage A frame)  the full expression, possibly another face

    target = base, moved by the small dense flow base -> expr  (brows, cheeks, jaw go where the expression has them; the skin, the
             brow hairs and the light stay the reference's own)
           + the creases of expr (band-passed log luminance on skin only: furrows, nose wrinkles, smile lines)
           + inside of the mouth and the eye openings from expr, in the reference's colour tone
           + the reference's own background

`upper` (0..1) is how much of the UPPER face may be moved. It is 0 for happy: there the clip's brows and nose are the other man's, and
the base renderer already draws the upper half of a smile; only the mouth and the cheeks follow the clip.

These are TRAINING TARGETS. Nothing is composited while streaming: the live renderer is still one network with one base frame.
"""
from __future__ import annotations

import threading

import numpy as np

UPPER = {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}      # emotion id -> share of the upper-face geometry / creases taken from expr
FLOW_SMOOTH, CREASE_LOW, CREASE_HIGH, LID_SMOOTH = 5.0, 0.7, 16.0, 5.0         # px at 512
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def _g(x, s):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), s)


def _ellipse(p, kx, ky, dy=0.0, size=512):
    import cv2
    c, w = (p.min(0) + p.max(0)) / 2, float(np.ptp(p[:, 0]))
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1] + dy * w)), (int(kx * w), int(ky * w)), 0, 0, 360, 1, -1)
    return m


def _local_norm(y, s=10.0):
    """Local contrast normalisation: the flow must follow features, not the different light of the two frames."""
    m = _g(y, s)
    d = np.sqrt(np.maximum(_g((y - m) ** 2, 1.5 * s), 1e-6))
    return np.clip((y - m) / (d + 6.0) * 40.0 + 128.0, 0, 255).astype(np.uint8)


def fit_share(m, happy, ridge: float = 1.0) -> dict:
    """Linear read-out motion -> share of `happy` (0..1). A fade between two emotions has no single label, but `upper` must follow it
    smoothly. Fitted on frames of one emotion only; on held-out live sessions: happy 0.996, the other emotions 0.000, inside fades
    correlation 0.99 with the engine's true weight."""
    m, y = np.asarray(m, np.float64), np.asarray(happy, np.float64)
    mu, sd = m.mean(0), m.std(0) + 1e-6
    A = np.concatenate([(m - mu) / sd, np.ones((len(m), 1))], 1)
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    return {"w": (w[:-1] / sd).tolist(), "b": float(w[-1] - (w[:-1] / sd) @ mu)}


def upper_of(m, share: dict) -> np.ndarray:
    """m [N,32] raw -> [N] the `upper` value of IdentityLock (1 = every emotion but happy)."""
    h = np.clip((np.asarray(m, np.float64) @ np.asarray(share["w"]) + share["b"] - 0.15) / 0.7, 0.0, 1.0)
    return UPPER[2] * (1.0 - h) + UPPER[1] * h


class IdentityLock:
    def __init__(self, ref_u8, lm):
        """ref_u8 [512,512,3] RGB = weights/ref.jpeg, lm [68,2] its normalized landmarks."""
        import cv2
        from qwen_avatar.renderer_regions import silhouette
        if ref_u8.shape[:2] != (512, 512):
            raise ValueError("IdentityLock works on 512 x 512 frames")
        p = np.asarray(lm, np.float32)[:, :2] * 512.0
        self.ref = np.asarray(ref_u8, np.float32)
        self.eyes = _g(np.maximum(_ellipse(p[36:42], 0.62, 0.36), _ellipse(p[42:48], 0.62, 0.36)), 4)
        self.mouth = _g(_ellipse(p[48:60], 0.66, 0.42, 0.08), 7)
        up = p[17:27].copy()
        up[:, 1] -= 95
        face = np.zeros((512, 512), np.float32)
        cv2.fillConvexPoly(face, cv2.convexHull(np.concatenate([p[:27], up]).astype(np.int32)), 1)
        self.face = _g(cv2.erode(face, np.ones((9, 9))), 6)
        head = silhouette(np.asarray(ref_u8, np.uint8), p, grow=16)
        self.head = _g(head.astype(np.float32), 4)[..., None]
        self.around = (cv2.dilate(head.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~head      # plain background next to the head
        self.lids = _g(np.maximum(_ellipse(p[36:42], 1.05, 0.75), _ellipse(p[42:48], 1.05, 0.75)), 6)     # skin that a blink moves
        self.yy, self.xx = np.mgrid[0:512, 0:512].astype(np.float32)
        self.low = 1.0 / (1.0 + np.exp(-(self.yy - p[33, 1]) / 9.0))                        # 0 above the nose base, 1 below
        self.ring = {k: np.clip(_g(m, 14) - 0.6 * m, 0, 1) for k, m in (("eyes", self.eyes), ("mouth", self.mouth))}
        self.tls = threading.local()                       # the flow object keeps buffers: one per thread (stage B2 locks frames in parallel)

    def _flow(self, a, b):
        import cv2
        d = getattr(self.tls, "dis", None)
        if d is None:
            d = self.tls.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            d.setFinestScale(1)
        return d.calc(a, b, None)

    def on_ref_background(self, frame) -> np.ndarray:
        """float32 frame with one constant colour offset, so that the plain background next to the head has the colour it has in ref.jpeg.
        The untouched renderer tints the whole picture by up to ~3 (0-255), differently for every frame."""
        b = np.asarray(frame, np.float32)
        return b + (self.ref - b)[self.around].mean(0)

    def _paste(self, out, src, like, name, tone=None):
        """The inside of the mouth / the eye opening of `src`, shifted to the colour tone around it in `like`. tone: the frame of the same
        photo that has the same pose as `like` (a shut lid is no other skin tone: a blink is measured with open eyes)."""
        m, r = getattr(self, name)[..., None], self.ring[name][..., None]
        return out * (1 - m) + (src + ((like - (src if tone is None else tone)) * r).sum((0, 1)) / r.sum()) * m

    def __call__(self, base, expr, upper: float = 1.0, eyes=None) -> np.ndarray:
        """base, expr [512,512,3] RGB uint8 of the SAME motion with open eyes; eyes: the frame whose eye openings are shown (a blink
        phase of expr; default expr itself, so the lids of a blink never disturb the flow) -> uint8 target."""
        import cv2
        b, x = self.on_ref_background(base), np.asarray(expr, np.float32)          # no halo against the reference background
        part = upper + (1.0 - upper) * self.low
        f = self._flow(_local_norm(x @ LUM), _local_norm(b @ LUM))
        w = cv2.remap(b, self.xx + _g(f[..., 0], FLOW_SMOOTH) * part, self.yy + _g(f[..., 1], FLOW_SMOOTH) * part, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
        yw = w @ LUM
        r = np.log((x @ LUM + 8.0) / (np.maximum(yw, 0) + 8.0))
        hair = _g(np.clip((_g(yw, 18) - _g(yw, 1.5) - 14.0) / 14.0, 0, 1), 2)                   # brow hairs keep the reference's look
        k = self.face * (1 - np.maximum(self.eyes, self.mouth)) * (1 - hair) * part
        out = np.clip((w + 8.0) * np.exp(np.clip((_g(r, CREASE_LOW) - _g(r, CREASE_HIGH)) * k, -0.7, 0.5))[..., None] - 8.0, 0, 255)
        out = self._paste(out, x, w, "mouth")
        e = x if eyes is None else np.asarray(eyes, np.float32)
        out = self._paste(out, e, w, "eyes", tone=x)
        if eyes is not None:                                              # around the opening a blink adds only its soft shading: taken pixel by
            k = 1 - self.eyes                                             # pixel, the fold line of the open eye would leave a bright ghost
            out = out + _g((e - x) * k[..., None], LID_SMOOTH) / (_g(k, LID_SMOOTH) + 0.05)[..., None] * (self.lids * k)[..., None]
        out = out * self.head + self.ref * (1 - self.head)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
