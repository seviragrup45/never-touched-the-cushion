#!/usr/bin/env python3
"""
Never Touched It — Stage 2 pure Python stdlib illustration renderer.

Generates a deterministic 1024x1024 flat vector-style illustration with soft
shading, rim lighting, analytic anti-aliased polygons, seamless SDF strokes,
and a custom PNG encoder (no Pillow, no NumPy, stdlib only).
"""

import math
import os
import random
import struct
import zlib

W = 1024
H = 1024


# ---------------------------------------------------------------------------
# Math & Color Utilities
# ---------------------------------------------------------------------------

def clamp(v, lo=0.0, hi=1.0):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp_c(c0, c1, t):
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    )


def rot_pt(x, y, cx, cy, cos_a, sin_a):
    dx = x - cx
    dy = y - cy
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)


def xform_poly(pts, cx, cy, angle):
    ca = math.cos(angle)
    sa = math.sin(angle)
    return [rot_pt(x, y, cx, cy, ca, sa) for (x, y) in pts]


def make_xform(cx, cy, angle):
    ca = math.cos(angle)
    sa = math.sin(angle)

    def tf(x, y):
        dx = x - cx
        dy = y - cy
        return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)

    return tf


# ---------------------------------------------------------------------------
# Geometry / Curve Builders
# ---------------------------------------------------------------------------

def sample_cubic(p0, p1, p2, p3, steps=18, include_end=False):
    pts = []
    n = steps + 1 if include_end else steps
    for i in range(n):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = mt2 * mt * p0[0] + 3 * mt2 * t * p1[0] + 3 * mt * t2 * p2[0] + t2 * t * p3[0]
        y = mt2 * mt * p0[1] + 3 * mt2 * t * p1[1] + 3 * mt * t2 * p2[1] + t2 * t * p3[1]
        pts.append((x, y))
    return pts


def closed_bezier(anchors, steps=16):
    """Anchors: [((x,y), (in_dx,in_dy), (out_dx,out_dy)), ...]."""
    n = len(anchors)
    pts = []
    for i in range(n):
        p0, _, out0 = anchors[i]
        p3, in3, _ = anchors[(i + 1) % n]
        p1 = (p0[0] + out0[0], p0[1] + out0[1])
        p2 = (p3[0] + in3[0], p3[1] + in3[1])
        pts.extend(sample_cubic(p0, p1, p2, p3, steps, include_end=False))
    return pts


def smooth_closed(points, tension=0.20, steps=12):
    n = len(points)
    pts = []
    for i in range(n):
        pp = points[(i - 1) % n]
        p0 = points[i]
        p1 = points[(i + 1) % n]
        pn = points[(i + 2) % n]
        c1 = (p0[0] + (p1[0] - pp[0]) * tension, p0[1] + (p1[1] - pp[1]) * tension)
        c2 = (p1[0] - (pn[0] - p0[0]) * tension, p1[1] - (pn[1] - p0[1]) * tension)
        pts.extend(sample_cubic(p0, c1, c2, p1, steps, include_end=False))
    return pts


def ellipse_poly(cx, cy, rx, ry, rot=0.0, steps=64):
    ca = math.cos(rot)
    sa = math.sin(rot)
    pts = []
    step = 2.0 * math.pi / steps
    for i in range(steps):
        a = i * step
        lx = rx * math.cos(a)
        ly = ry * math.sin(a)
        pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
    return pts


def rounded_rect_poly(x0, y0, x1, y1, r, steps=10):
    r = min(r, (x1 - x0) * 0.5, (y1 - y0) * 0.5)
    corners = [
        (x1 - r, y0 + r, -math.pi * 0.5, 0.0),
        (x1 - r, y1 - r, 0.0, math.pi * 0.5),
        (x0 + r, y1 - r, math.pi * 0.5, math.pi),
        (x0 + r, y0 + r, math.pi, math.pi * 1.5),
    ]
    pts = []
    for cx, cy, a0, a1 in corners:
        for i in range(steps + 1):
            a = a0 + (a1 - a0) * i / steps
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _edge_list(poly):
    edges = []
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if y0 == y1:
            continue
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
    return edges


# ---------------------------------------------------------------------------
# Color Shaders
# ---------------------------------------------------------------------------

def lin_grad(x0, y0, x1, y1, c0, c1):
    dx = x1 - x0
    dy = y1 - y0
    inv = 1.0 / max(1e-6, dx * dx + dy * dy)

    def fn(x, y):
        t = clamp(((x - x0) * dx + (y - y0) * dy) * inv)
        return lerp_c(c0, c1, t)

    return fn


def rad_grad(cx, cy, rx, ry, c_in, c_out, power=1.0):
    irx = 1.0 / max(1e-6, rx)
    iry = 1.0 / max(1e-6, ry)

    def fn(x, y):
        d = clamp(math.hypot((x - cx) * irx, (y - cy) * iry))
        if power != 1.0:
            d = d ** power
        return lerp_c(c_in, c_out, smoothstep(d))

    return fn


# ---------------------------------------------------------------------------
# Pure-Stdlib Raster Canvas (bytearray RGB)
# ---------------------------------------------------------------------------

class Canvas:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.buf = bytearray(width * height * 3)

    def fill_background(self, fn):
        w, h, buf = self.w, self.h, self.buf
        for y in range(h):
            row = y * w * 3
            for x in range(w):
                r, g, b = fn(x, y)
                idx = row + x * 3
                buf[idx] = int(clamp(r, 0, 255))
                buf[idx + 1] = int(clamp(g, 0, 255))
                buf[idx + 2] = int(clamp(b, 0, 255))

    def fill_poly(self, poly, shader, alpha=1.0, sub_y=4):
        """Scanline fill with vertical supersampling + analytic horizontal coverage."""
        if len(poly) < 3 or alpha <= 0.0:
            return
        w, h, buf = self.w, self.h, self.buf
        ys = [p[1] for p in poly]
        xs = [p[0] for p in poly]
        y_min = max(0, int(math.floor(min(ys))))
        y_max = min(h - 1, int(math.ceil(max(ys))))
        x_min = max(0, int(math.floor(min(xs))) - 1)
        x_max = min(w - 1, int(math.ceil(max(xs))) + 1)
        if y_min > y_max or x_min > x_max:
            return

        edges = _edge_list(poly)
        is_const = isinstance(shader, tuple)
        inv_sub = 1.0 / sub_y
        span_w = x_max - x_min + 1
        cov = [0.0] * span_w

        for y in range(y_min, y_max + 1):
            for i in range(span_w):
                cov[i] = 0.0
            active = False
            for s in range(sub_y):
                sy = y + (s + 0.5) * inv_sub
                xs_hit = []
                for ey0, ey1, ex0, dxdy in edges:
                    if ey0 <= sy < ey1:
                        xs_hit.append(ex0 + (sy - ey0) * dxdy)
                if len(xs_hit) < 2:
                    continue
                xs_hit.sort()
                for k in range(0, len(xs_hit) - 1, 2):
                    xa = xs_hit[k]
                    xb = xs_hit[k + 1]
                    if xb <= x_min or xa >= x_max + 1:
                        continue
                    active = True
                    xa_c = max(xa, float(x_min))
                    xb_c = min(xb, float(x_max + 1))
                    ix0 = int(math.floor(xa_c))
                    ix1 = int(math.floor(xb_c))
                    if ix0 == ix1:
                        cov[ix0 - x_min] += (xb_c - xa_c) * inv_sub
                    else:
                        cov[ix0 - x_min] += (ix0 + 1 - xa_c) * inv_sub
                        for ix in range(ix0 + 1, min(ix1, x_max + 1)):
                            cov[ix - x_min] += inv_sub
                        if ix1 <= x_max:
                            cov[ix1 - x_min] += (xb_c - ix1) * inv_sub
            if not active:
                continue
            row = y * w * 3
            if is_const:
                cr, cg, cb = shader
                for i in range(span_w):
                    c = cov[i]
                    if c > 0.002:
                        a = c * alpha
                        idx = row + (x_min + i) * 3
                        if a >= 0.998:
                            buf[idx] = int(cr)
                            buf[idx + 1] = int(cg)
                            buf[idx + 2] = int(cb)
                        else:
                            inv = 1.0 - a
                            buf[idx] = int(buf[idx] * inv + cr * a)
                            buf[idx + 1] = int(buf[idx + 1] * inv + cg * a)
                            buf[idx + 2] = int(buf[idx + 2] * inv + cb * a)
            else:
                for i in range(span_w):
                    c = cov[i]
                    if c > 0.002:
                        x = x_min + i
                        cr, cg, cb = shader(x, y)
                        a = c * alpha
                        idx = row + x * 3
                        if a >= 0.998:
                            buf[idx] = int(clamp(cr, 0, 255))
                            buf[idx + 1] = int(clamp(cg, 0, 255))
                            buf[idx + 2] = int(clamp(cb, 0, 255))
                        else:
                            inv = 1.0 - a
                            buf[idx] = int(clamp(buf[idx] * inv + cr * a, 0, 255))
                            buf[idx + 1] = int(clamp(buf[idx + 1] * inv + cg * a, 0, 255))
                            buf[idx + 2] = int(clamp(buf[idx + 2] * inv + cb * a, 0, 255))

    def stroke(self, pts, width, color, alpha=1.0, closed=False):
        """Seamless SDF path stroke using max-coverage accumulation (zero dot/join artifacts)."""
        n = len(pts)
        if n < 2 or width <= 0.0 or alpha <= 0.0:
            return
        r = width * 0.5
        pad = r + 1.5
        w, h, buf = self.w, self.h, self.buf
        count = n if closed else n - 1
        cov_map = {}

        for i in range(count):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            dx = x1 - x0
            dy = y1 - y0
            len2 = dx * dx + dy * dy
            bx0 = max(0, int(math.floor(min(x0, x1) - pad)))
            bx1 = min(w - 1, int(math.ceil(max(x0, x1) + pad)))
            by0 = max(0, int(math.floor(min(y0, y1) - pad)))
            by1 = min(h - 1, int(math.ceil(max(y0, y1) + pad)))
            r_lim = r + 0.65
            r_lim2 = r_lim * r_lim
            for y in range(by0, by1 + 1):
                py = y + 0.5
                row_key = y * w
                for x in range(bx0, bx1 + 1):
                    px = x + 0.5
                    if len2 > 1e-9:
                        t = ((px - x0) * dx + (py - y0) * dy) / len2
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                        vx = px - (x0 + t * dx)
                        vy = py - (y0 + t * dy)
                    else:
                        vx = px - x0
                        vy = py - y0
                    d2 = vx * vx + vy * vy
                    if d2 < r_lim2:
                        c = clamp(r + 0.5 - math.sqrt(d2), 0.0, 1.0)
                        if c > 0.002:
                            key = row_key + x
                            prev = cov_map.get(key)
                            if prev is None or c > prev:
                                cov_map[key] = c

        cr, cg, cb = color
        for key, c in cov_map.items():
            a = c * alpha
            idx = key * 3
            if a >= 0.998:
                buf[idx] = int(cr)
                buf[idx + 1] = int(cg)
                buf[idx + 2] = int(cb)
            else:
                inv = 1.0 - a
                buf[idx] = int(buf[idx] * inv + cr * a)
                buf[idx + 1] = int(buf[idx + 1] * inv + cg * a)
                buf[idx + 2] = int(buf[idx + 2] * inv + cb * a)

    def stroke_tapered(self, pts, w_start, w_end, color, alpha=1.0):
        """Seamless tapered stroke (great for expressive eyebrows & whiskers)."""
        n = len(pts)
        if n < 2 or alpha <= 0.0:
            return
        w, h, buf = self.w, self.h, self.buf
        cov_map = {}
        denom = float(n - 1)
        for i in range(n - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            r0 = lerp(w_start, w_end, i / denom) * 0.5
            r1 = lerp(w_start, w_end, (i + 1) / denom) * 0.5
            rmax = max(r0, r1)
            pad = rmax + 1.5
            dx = x1 - x0
            dy = y1 - y0
            len2 = dx * dx + dy * dy
            bx0 = max(0, int(math.floor(min(x0, x1) - pad)))
            bx1 = min(w - 1, int(math.ceil(max(x0, x1) + pad)))
            by0 = max(0, int(math.floor(min(y0, y1) - pad)))
            by1 = min(h - 1, int(math.ceil(max(y0, y1) + pad)))
            for y in range(by0, by1 + 1):
                py = y + 0.5
                row_key = y * w
                for x in range(bx0, bx1 + 1):
                    px = x + 0.5
                    if len2 > 1e-9:
                        t = clamp(((px - x0) * dx + (py - y0) * dy) / len2)
                        vx = px - (x0 + t * dx)
                        vy = py - (y0 + t * dy)
                    else:
                        t = 0.0
                        vx = px - x0
                        vy = py - y0
                    r = lerp(r0, r1, t)
                    d = math.hypot(vx, vy)
                    if d < r + 0.65:
                        c = clamp(r + 0.5 - d, 0.0, 1.0)
                        if c > 0.002:
                            key = row_key + x
                            prev = cov_map.get(key)
                            if prev is None or c > prev:
                                cov_map[key] = c
        cr, cg, cb = color
        for key, c in cov_map.items():
            a = c * alpha
            idx = key * 3
            inv = 1.0 - a
            buf[idx] = int(buf[idx] * inv + cr * a)
            buf[idx + 1] = int(buf[idx + 1] * inv + cg * a)
            buf[idx + 2] = int(buf[idx + 2] * inv + cb * a)

    def circle(self, cx, cy, r, color, alpha=1.0):
        w, h, buf = self.w, self.h, self.buf
        x0 = max(0, int(math.floor(cx - r - 1.5)))
        x1 = min(w - 1, int(math.ceil(cx + r + 1.5)))
        y0 = max(0, int(math.floor(cy - r - 1.5)))
        y1 = min(h - 1, int(math.ceil(cy + r + 1.5)))
        cr, cg, cb = color
        lim = r + 0.65
        lim2 = lim * lim
        for y in range(y0, y1 + 1):
            dy = (y + 0.5) - cy
            dy2 = dy * dy
            row = y * w * 3
            for x in range(x0, x1 + 1):
                dx = (x + 0.5) - cx
                d2 = dx * dx + dy2
                if d2 < lim2:
                    a = clamp(r + 0.5 - math.sqrt(d2)) * alpha
                    if a > 0.002:
                        idx = row + x * 3
                        if a >= 0.998:
                            buf[idx] = int(cr)
                            buf[idx + 1] = int(cg)
                            buf[idx + 2] = int(cb)
                        else:
                            inv = 1.0 - a
                            buf[idx] = int(buf[idx] * inv + cr * a)
                            buf[idx + 1] = int(buf[idx + 1] * inv + cg * a)
                            buf[idx + 2] = int(buf[idx + 2] * inv + cb * a)

    def ellipse_soft(self, cx, cy, rx, ry, color, alpha=1.0, power=1.8, rot=0.0):
        w, h, buf = self.w, self.h, self.buf
        max_r = max(rx, ry)
        x0 = max(0, int(math.floor(cx - max_r - 1)))
        x1 = min(w - 1, int(math.ceil(cx + max_r + 1)))
        y0 = max(0, int(math.floor(cy - max_r - 1)))
        y1 = min(h - 1, int(math.ceil(cy + max_r + 1)))
        cr, cg, cb = color
        ca = math.cos(-rot)
        sa = math.sin(-rot)
        irx = 1.0 / rx
        iry = 1.0 / ry
        for y in range(y0, y1 + 1):
            dy = (y + 0.5) - cy
            row = y * w * 3
            for x in range(x0, x1 + 1):
                dx = (x + 0.5) - cx
                lx = (dx * ca - dy * sa) * irx
                ly = (dx * sa + dy * ca) * iry
                d2 = lx * lx + ly * ly
                if d2 < 1.0:
                    a = ((1.0 - d2) ** power) * alpha
                    if a > 0.002:
                        idx = row + x * 3
                        inv = 1.0 - a
                        buf[idx] = int(buf[idx] * inv + cr * a)
                        buf[idx + 1] = int(buf[idx + 1] * inv + cg * a)
                        buf[idx + 2] = int(buf[idx + 2] * inv + cb * a)

    def additive_glow(self, cx, cy, rx, ry, color, alpha=0.18, power=2.0):
        w, h, buf = self.w, self.h, self.buf
        x0 = max(0, int(math.floor(cx - rx)))
        x1 = min(w - 1, int(math.ceil(cx + rx)))
        y0 = max(0, int(math.floor(cy - ry)))
        y1 = min(h - 1, int(math.ceil(cy + ry)))
        cr, cg, cb = color
        irx = 1.0 / rx
        iry = 1.0 / ry
        for y in range(y0, y1 + 1):
            dy = (y + 0.5 - cy) * iry
            dy2 = dy * dy
            row = y * w * 3
            for x in range(x0, x1 + 1):
                dx = (x + 0.5 - cx) * irx
                d2 = dx * dx + dy2
                if d2 < 1.0:
                    a = ((1.0 - d2) ** power) * alpha
                    idx = row + x * 3
                    r = buf[idx] + cr * a
                    g = buf[idx + 1] + cg * a
                    b = buf[idx + 2] + cb * a
                    buf[idx] = 255 if r > 255 else int(r)
                    buf[idx + 1] = 255 if g > 255 else int(g)
                    buf[idx + 2] = 255 if b > 255 else int(b)

    def apply_vignette(self, strength=0.30, warm_tint=True):
        w, h, buf = self.w, self.h, self.buf
        cx = w * 0.5
        cy = h * 0.45
        irx = 1.0 / (w * 0.64)
        iry = 1.0 / (h * 0.64)
        for y in range(h):
            dy = (y - cy) * iry
            dy2 = dy * dy
            row = y * w * 3
            for x in range(w):
                dx = (x - cx) * irx
                d2 = dx * dx + dy2
                if d2 > 0.36:
                    f = clamp((d2 - 0.36) / 1.15)
                    f2 = f * f
                    dr = 1.0 - strength * f2 * (0.94 if warm_tint else 1.0)
                    dg = 1.0 - strength * f2
                    db = 1.0 - strength * f2 * (1.08 if warm_tint else 1.0)
                    idx = row + x * 3
                    buf[idx] = int(buf[idx] * dr)
                    buf[idx + 1] = int(buf[idx + 1] * dg)
                    buf[idx + 2] = int(buf[idx + 2] * db)


# ---------------------------------------------------------------------------
# Custom Pure-Stdlib PNG Encoder
# ---------------------------------------------------------------------------

def save_png(path, width, height, rgb_bytes):
    def chunk(ctype, data):
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0
        src = y * stride
        dst = y * (stride + 1) + 1
        raw[dst:dst + stride] = rgb_bytes[src:src + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


# ---------------------------------------------------------------------------
# Organic Cotton Fluff Renderer
# ---------------------------------------------------------------------------

def draw_fluff(canvas, cx, cy, scale, rng, shadow_alpha=0.22, wisps=True, cool_shift=0, flat_bottom=False):
    """Draw dimensional cotton stuffing puff with cool ambient underside & wispy fibers."""
    lobes = []
    n = rng.randint(6, 10)
    for i in range(n):
        ang = (2.0 * math.pi * i / n) + rng.uniform(-0.26, 0.26)
        dist = scale * rng.uniform(0.28, 0.68)
        dy_scale = 0.56 if flat_bottom else 0.78
        lr = scale * rng.uniform(0.32, 0.54)
        lobes.append((cx + math.cos(ang) * dist, cy + math.sin(ang) * dist * dy_scale, lr))
    # Core anchor lobes so puffs feel fluffy and full, never hollow
    lobes.append((cx, cy - scale * 0.06, scale * rng.uniform(0.46, 0.60)))
    lobes.append((cx + rng.uniform(-0.18, 0.18) * scale, cy + scale * 0.04, scale * rng.uniform(0.36, 0.48)))

    if shadow_alpha > 0.0:
        canvas.ellipse_soft(
            cx + scale * 0.06,
            cy + scale * (0.42 if flat_bottom else 0.52),
            scale * 1.24,
            scale * 0.42,
            (58, 42, 34),
            shadow_alpha,
            power=1.65,
        )

    # Cool blue-grey underside separates bright white fluff from warm cream walls
    shade_lo = (188 - cool_shift, 194 - cool_shift, 202 - cool_shift)
    shade_mid = (224 - cool_shift // 2, 227 - cool_shift // 2, 230 - cool_shift // 2)
    body = (247, 246, 243)
    hi = (255, 254, 251)

    for lx, ly, lr in lobes:
        canvas.circle(lx + scale * 0.03, ly + scale * 0.10, lr * 1.06, shade_lo)
    for lx, ly, lr in lobes:
        canvas.circle(lx + scale * 0.015, ly + scale * 0.045, lr * 0.99, shade_mid)
    for lx, ly, lr in lobes:
        canvas.circle(lx - lr * 0.06, ly - lr * 0.06, lr * 0.92, body)
    # Warm top-left key-light tufts
    for lx, ly, lr in lobes:
        canvas.circle(lx - lr * 0.18, ly - lr * 0.22, lr * 0.54, hi, alpha=0.86)

    # Wispy loose cotton fibers curling off the edges
    if wisps and scale >= 14:
        wisp_count = 3 if scale < 34 else 5
        for _ in range(wisp_count):
            a = rng.uniform(0, 2.0 * math.pi)
            sx = cx + math.cos(a) * scale * rng.uniform(0.68, 0.92)
            sy = cy + math.sin(a) * scale * rng.uniform(0.50, 0.72)
            a2 = a + rng.uniform(-0.7, 0.7)
            mx = sx + math.cos(a2) * scale * rng.uniform(0.18, 0.34)
            my = sy + math.sin(a2) * scale * rng.uniform(0.18, 0.34)
            a3 = a2 + rng.uniform(-1.0, 1.0)
            ex = mx + math.cos(a3) * scale * rng.uniform(0.14, 0.28)
            ey = my + math.sin(a3) * scale * rng.uniform(0.14, 0.28)
            curve = sample_cubic((sx, sy), (mx, my), (mx, my), (ex, ey), steps=8, include_end=True)
            canvas.stroke_tapered(curve, max(1.8, scale * 0.08), 0.7, (252, 251, 248), alpha=0.88)


def draw_fluff_mass(canvas, cx, cy, rx, ry, rng, count=8, base_scale=46):
    """Build a continuous snowdrift bank of overlapping fluff puffs."""
    for i in range(count):
        t = i / max(1, count - 1)
        ox = cx + lerp(-rx, rx, t) + rng.uniform(-rx * 0.12, rx * 0.12)
        oy = cy + rng.uniform(-ry * 0.65, ry * 0.65)
        sc = base_scale * rng.uniform(0.75, 1.22)
        draw_fluff(canvas, ox, oy, sc, rng, shadow_alpha=0.18, wisps=(i % 2 == 0), cool_shift=rng.randint(0, 8), flat_bottom=True)


# ---------------------------------------------------------------------------
# Scene Layers: Living Room, Crooked Frame, Rug
# ---------------------------------------------------------------------------

def draw_room(canvas):
    wall_top = (247, 235, 212)
    wall_mid = (239, 218, 186)
    wall_low = (224, 196, 160)
    floor_top = (154, 108, 72)
    floor_bot = (106, 68, 44)

    def bg_fn(x, y):
        if y < 676:
            t = y / 676.0
            c = lerp_c(wall_top, wall_mid, clamp(t * 1.4)) if t < 0.65 else lerp_c(wall_mid, wall_low, (t - 0.65) / 0.35)
            # Subtle warm wallpaper vertical sheen
            stripe = math.sin(x * 0.085) * 2.2
            c = (c[0] + stripe, c[1] + stripe * 0.85, c[2] + stripe * 0.6)
            # Soft diagonal sunlit window wash from top-left
            diag = (x * 0.72 + y * 0.96)
            beam = math.exp(-((diag - 390.0) / 300.0) ** 2) * clamp(1.0 - y / 700.0)
            c = (c[0] + beam * 22.0, c[1] + beam * 18.0, c[2] + beam * 11.0)
            return c
        else:
            t = (y - 676.0) / (H - 676.0)
            c = lerp_c(floor_top, floor_bot, t)
            # Subtle perspective floorboard seams
            row_h = 34.0 + t * 24.0
            local_y = (y - 676.0) % row_h
            if local_y < 2.2:
                c = (c[0] * 0.74, c[1] * 0.74, c[2] * 0.74)
            # Staggered vertical plank joints with gentle perspective fan
            plank_row = int((y - 676.0) / 44.0)
            px = (x - 512.0) / (0.68 + t * 0.62) + plank_row * 130.0
            if abs((px % 220.0) - 110.0) < 1.3:
                c = (c[0] * 0.78, c[1] * 0.78, c[2] * 0.78)
            grain = math.sin(y * 0.25 + math.sin(x * 0.018) * 3.0) * 3.2
            return (c[0] + grain, c[1] + grain * 0.8, c[2] + grain * 0.55)

    canvas.fill_background(bg_fn)

    # Crisp baseboard molding
    canvas.fill_poly([(-8, 638), (1032, 638), (1032, 678), (-8, 678)], (242, 230, 210))
    canvas.fill_poly([(-8, 636), (1032, 636), (1032, 646), (-8, 646)], (250, 240, 224))
    canvas.stroke([(0, 636), (1024, 636)], 2.5, (206, 184, 154))
    canvas.stroke([(0, 650), (1024, 650)], 1.6, (214, 194, 166), alpha=0.7)
    canvas.stroke([(0, 678), (1024, 678)], 3.0, (86, 56, 36))

    # Subtle crooked framed artwork on wall upper-left (knocked askew in the chaos!)
    fcx, fcy = 182, 166
    fang = -0.115
    # Wall nail above frame
    canvas.circle(fcx, 66, 5.5, (92, 68, 52))
    canvas.stroke([(fcx, 68), (fcx - 36, 98)], 2.0, (124, 98, 76), alpha=0.8)
    canvas.stroke([(fcx, 68), (fcx + 42, 90)], 2.0, (124, 98, 76), alpha=0.8)
    # Soft drop shadow behind crooked frame
    sh = xform_poly(rounded_rect_poly(fcx - 84, fcy - 68, fcx + 96, fcy + 82, 6), fcx, fcy, fang)
    canvas.fill_poly(sh, (112, 82, 58), alpha=0.22)
    outer = xform_poly(rounded_rect_poly(fcx - 90, fcy - 74, fcx + 90, fcy + 74, 6), fcx, fcy, fang)
    canvas.fill_poly(outer, lin_grad(fcx - 90, fcy - 74, fcx + 90, fcy + 74, (138, 92, 58), (94, 60, 36)))
    canvas.stroke(outer, 2.5, (64, 40, 24), closed=True)
    mat = xform_poly(rounded_rect_poly(fcx - 74, fcy - 58, fcx + 74, fcy + 58, 3), fcx, fcy, fang)
    canvas.fill_poly(mat, (250, 242, 226))
    art = xform_poly(rounded_rect_poly(fcx - 62, fcy - 46, fcx + 62, fcy + 46, 2), fcx, fcy, fang)
    canvas.fill_poly(art, (206, 220, 214))
    hills1 = xform_poly([(fcx - 62, fcy + 26), (fcx - 24, fcy - 10), (fcx + 12, fcy + 22), (fcx + 36, fcy + 2), (fcx + 62, fcy + 28), (fcx + 62, fcy + 46), (fcx - 62, fcy + 46)], fcx, fcy, fang)
    canvas.fill_poly(hills1, (124, 158, 142))
    sun_x, sun_y = rot_pt(fcx + 32, fcy - 22, fcx, fcy, math.cos(fang), math.sin(fang))
    canvas.circle(sun_x, sun_y, 13, (232, 144, 92))

    # Diagonal translucent sunlight beam
    beam_poly = [(0, 0), (360, 0), (760, 680), (260, 680)]
    canvas.fill_poly(beam_poly, (255, 246, 220), alpha=0.09)

    # Perspective woven terracotta rug with cream geometric border
    rug = [(118, 728), (906, 728), (1024, 1024), (0, 1024)]
    canvas.fill_poly(rug, lin_grad(512, 728, 512, 1024, (198, 98, 72), (146, 62, 46)))
    border_outer = [(164, 756), (860, 756), (962, 1024), (62, 1024)]
    canvas.stroke(border_outer, 7.0, (238, 206, 156), alpha=0.88, closed=True)
    border_inner = [(194, 776), (830, 776), (918, 1024), (106, 1024)]
    canvas.stroke(border_inner, 3.0, (218, 154, 98), alpha=0.72, closed=True)
    # Side diamond motifs on visible edges of the rug
    for t in (0.28, 0.56, 0.84):
        ly = lerp(756, 1024, t)
        lx_left = lerp(180, 84, t)
        lx_right = lerp(844, 940, t)
        for dx in (lx_left, lx_right):
            dpoly = [(dx, ly - 11), (dx + 14, ly), (dx, ly + 11), (dx - 14, ly)]
            canvas.fill_poly(dpoly, (238, 206, 156), alpha=0.45)

    # Cream woven fringe along top/left/right visible edge
    for i in range(14):
        t = i / 13.0
        fx = lerp(118, 6, t)
        fy = lerp(732, 1018, t)
        canvas.stroke([(fx, fy), (fx - 18, fy + 2)], 3.0, (238, 224, 198), alpha=0.82)
        rx = lerp(906, 1018, t)
        canvas.stroke([(rx, fy), (rx + 18, fy + 2)], 3.0, (238, 224, 198), alpha=0.82)


# ---------------------------------------------------------------------------
# Deep Teal Mid-Century Sofa + Violently Shredded Cushion
# ---------------------------------------------------------------------------

def draw_sofa(canvas):
    teal_hi = (72, 156, 156)
    teal_mid = (36, 114, 116)
    teal_dark = (20, 72, 76)
    teal_deep = (12, 46, 50)
    piping = (18, 62, 66)
    edge = (12, 44, 48)

    # Wall + floor ambient occlusion shadows
    canvas.ellipse_soft(512, 744, 510, 56, (44, 28, 18), alpha=0.48, power=1.55)
    canvas.ellipse_soft(512, 560, 460, 180, (78, 56, 38), alpha=0.18, power=1.8)

    # Mid-century splayed walnut legs
    canvas.fill_poly([(128, 690), (160, 690), (140, 762), (120, 760)], (104, 68, 42))
    canvas.stroke([(128, 690), (160, 690), (140, 762), (120, 760)], 2.5, (58, 36, 22), closed=True)
    canvas.fill_poly([(864, 690), (896, 690), (904, 760), (884, 762)], (104, 68, 42))
    canvas.stroke([(864, 690), (896, 690), (904, 760), (884, 762)], 2.5, (58, 36, 22), closed=True)

    # Sofa back frame
    back = rounded_rect_poly(78, 258, 946, 584, 50)
    canvas.fill_poly(back, lin_grad(512, 258, 512, 584, teal_hi, teal_dark))
    canvas.stroke(back, 5.0, edge, closed=True)
    # Soft upper rim light along sofa crest
    canvas.stroke([(146, 266), (878, 266)], 4.0, (124, 198, 194), alpha=0.45)

    # Left intact tufted backrest cushion
    lb = rounded_rect_poly(126, 286, 496, 548, 38)
    canvas.fill_poly(lb, lin_grad(180, 286, 440, 548, (64, 146, 146), teal_dark))
    canvas.stroke(lb, 3.6, piping, closed=True)
    for bx, by in [(248, 396), (376, 396)]:
        canvas.ellipse_soft(bx, by + 3, 18, 18, teal_deep, alpha=0.42, power=1.5)
        canvas.circle(bx, by, 7.5, teal_dark)
        canvas.circle(bx - 2, by - 2, 2.5, teal_hi, alpha=0.6)

    # Right backrest cushion — RIPPED WIDE OPEN!
    rb = rounded_rect_poly(526, 286, 898, 548, 38)
    canvas.fill_poly(rb, lin_grad(580, 286, 860, 548, (64, 146, 146), teal_dark))
    canvas.stroke(rb, 3.6, piping, closed=True)
    for bx, by in [(648, 396), (782, 396)]:
        canvas.ellipse_soft(bx, by + 3, 18, 18, teal_deep, alpha=0.42, power=1.5)
        canvas.circle(bx, by, 7.5, teal_dark)

    # Sofa wooden front apron + base
    base = rounded_rect_poly(74, 536, 950, 710, 26)
    canvas.fill_poly(base, lin_grad(512, 536, 512, 710, teal_mid, teal_deep))
    canvas.stroke(base, 5.0, edge, closed=True)
    # Walnut bottom trim rail
    rail = rounded_rect_poly(96, 682, 928, 704, 6)
    canvas.fill_poly(rail, lin_grad(512, 682, 512, 704, (132, 86, 52), (82, 50, 30)))
    canvas.stroke(rail, 2.5, (52, 32, 18), closed=True)

    # Intact left seat cushion
    c_left = rounded_rect_poly(126, 516, 500, 628, 28)
    canvas.fill_poly(c_left, lin_grad(240, 516, 400, 628, teal_hi, teal_dark))
    canvas.stroke(c_left, 4.0, edge, closed=True)
    canvas.stroke([(158, 528), (470, 528)], 3.0, (124, 198, 194), alpha=0.42)

    # Right seat cushion — gutted shell leaning open!
    c_right = rounded_rect_poly(524, 512, 902, 630, 28)
    canvas.fill_poly(c_right, lin_grad(620, 512, 820, 630, teal_hi, teal_dark))
    canvas.stroke(c_right, 4.0, edge, closed=True)

    # HUGE dark cavity where stuffing exploded out of right side of sofa
    cavity = smooth_closed([
        (600, 344), (694, 314), (796, 348), (854, 424),
        (842, 518), (776, 578), (664, 586), (576, 540), (558, 424)
    ])
    canvas.fill_poly(cavity, (12, 38, 42))

    # Jagged torn teal fabric flaps curled back from the explosion
    flaps = [
        [(626, 336), (596, 284), (654, 306), (682, 266), (710, 320), (662, 332)],
        [(776, 340), (834, 294), (824, 356), (878, 368), (826, 406), (796, 378)],
        [(832, 474), (892, 496), (838, 526), (866, 574), (802, 558), (806, 510)],
        [(638, 566), (618, 622), (686, 594), (724, 632), (746, 580), (690, 568)],
    ]
    for fl in flaps:
        canvas.fill_poly(fl, lin_grad(fl[0][0], fl[0][1], fl[2][0], fl[2][1], teal_hi, teal_mid))
        canvas.stroke(fl, 3.0, edge, closed=True)
        # Pale inner lining along torn edge
        canvas.stroke([fl[0], fl[1], fl[2]], 1.8, (186, 214, 210), alpha=0.65)

    # Dangling torn upholstery threads
    canvas.stroke([(844, 306), (876, 320), (890, 354)], 2.0, (206, 224, 220), alpha=0.82)
    canvas.stroke([(604, 292), (578, 316), (572, 342)], 2.0, (206, 224, 220), alpha=0.82)
    canvas.stroke([(866, 568), (886, 594), (876, 622)], 1.8, (206, 224, 220), alpha=0.78)

    # Left rolled/plush mid-century arm
    arm_l = rounded_rect_poly(30, 416, 150, 694, 46)
    canvas.fill_poly(arm_l, lin_grad(30, 416, 150, 694, teal_hi, teal_deep))
    canvas.stroke(arm_l, 5.0, edge, closed=True)
    canvas.stroke([(52, 434), (116, 434)], 3.5, (132, 206, 202), alpha=0.45)

    # Right arm
    arm_r = rounded_rect_poly(874, 416, 994, 694, 46)
    canvas.fill_poly(arm_r, lin_grad(874, 416, 994, 694, teal_hi, teal_deep))
    canvas.stroke(arm_r, 5.0, edge, closed=True)
    canvas.stroke([(902, 434), (964, 434)], 3.5, (132, 206, 202), alpha=0.40)

    # Bonus storytelling prop: tossed & chewed accent throw-pillow resting on left seat cushion
    p_cx, p_cy, p_ang = 248, 536, -0.22
    canvas.ellipse_soft(p_cx + 4, p_cy + 56, 72, 16, (10, 38, 42), alpha=0.42, power=1.6)
    pillow = xform_poly(rounded_rect_poly(p_cx - 64, p_cy - 54, p_cx + 64, p_cy + 54, 24), p_cx, p_cy, p_ang)
    canvas.fill_poly(pillow, lin_grad(p_cx - 50, p_cy - 50, p_cx + 50, p_cy + 50, (236, 182, 82), (186, 124, 44)))
    canvas.stroke(pillow, 3.6, (108, 66, 24), closed=True)
    # Soft pillow center dimple / button seam
    pc = rot_pt(p_cx, p_cy, p_cx, p_cy, math.cos(p_ang), math.sin(p_ang))
    canvas.ellipse_soft(pc[0], pc[1] + 2, 14, 14, (148, 92, 30), alpha=0.35, power=1.5)
    canvas.circle(pc[0], pc[1], 5.5, (164, 106, 36))
    # Torn corner seam on the throw pillow spilling a tiny tuft of stuffing!
    tc_pt = rot_pt(p_cx + 50, p_cy - 44, p_cx, p_cy, math.cos(p_ang), math.sin(p_ang))
    canvas.circle(tc_pt[0], tc_pt[1], 11, (226, 229, 232))
    canvas.circle(tc_pt[0] - 2, tc_pt[1] - 2, 9, (252, 251, 248))
    canvas.circle(tc_pt[0] + 9, tc_pt[1] + 4, 8, (252, 251, 248))
    canvas.circle(tc_pt[0] - 6, tc_pt[1] + 6, 7, (246, 245, 242))


# ---------------------------------------------------------------------------
# Hero Golden Retriever Portrait (Expressive Side-Eye & Tilted Head)
# ---------------------------------------------------------------------------

def draw_dog(canvas):
    gold_hi = (250, 208, 122)
    gold_mid = (228, 158, 66)
    gold_deep = (176, 104, 34)
    ear_hi = (206, 130, 46)
    ear_dark = (144, 78, 24)
    cream_hi = (255, 247, 228)
    cream_mid = (248, 228, 188)
    cream_sh = (224, 190, 138)
    outline = (92, 50, 20)
    rim_col = (255, 238, 190)

    # Strong floor contact shadow anchoring the proud seated posture
    canvas.ellipse_soft(512, 868, 236, 52, (46, 24, 14), alpha=0.45, power=1.65)
    canvas.ellipse_soft(512, 858, 174, 34, (36, 18, 10), alpha=0.35, power=1.75)

    # Lush feathered golden tail curving proudly on the left side
    tail = closed_bezier([
        ((384, 738), (0, 0), (-72, 16)),
        ((268, 704), (36, 36), (-42, -46)),
        ((220, 608), (4, 48), (42, 4)),
        ((286, 650), (-30, -18), (44, 38)),
        ((396, 692), (-32, 0), (0, 0)),
    ], steps=14)
    canvas.fill_poly(tail, rad_grad(272, 650, 130, 108, gold_hi, gold_deep))
    # Tail feathering tufts
    for tx, ty, tr in [(248, 664, 22), (272, 694, 24), (308, 718, 22), (234, 636, 18)]:
        canvas.circle(tx, ty, tr, cream_mid, alpha=0.42)
    canvas.stroke(tail, 3.8, outline, alpha=0.68, closed=True)

    # Rounded sitting haunches (hind legs)
    haunch_l = ellipse_poly(390, 728, 102, 118, rot=-0.28)
    haunch_r = ellipse_poly(634, 728, 102, 118, rot=0.28)
    canvas.fill_poly(haunch_l, rad_grad(358, 684, 128, 140, gold_hi, gold_deep))
    canvas.stroke(haunch_l, 4.0, outline, alpha=0.66, closed=True)
    canvas.fill_poly(haunch_r, rad_grad(666, 684, 128, 140, gold_hi, gold_deep))
    canvas.stroke(haunch_r, 4.0, outline, alpha=0.66, closed=True)

    # Subtle hind paws tucked at the bottom outer sides
    for hx, rot_h in [(336, -0.25), (688, 0.25)]:
        hp = ellipse_poly(hx, 826, 36, 22, rot=rot_h)
        canvas.fill_poly(hp, rad_grad(hx, 818, 42, 28, gold_mid, gold_deep))
        canvas.stroke(hp, 3.2, outline, alpha=0.65, closed=True)

    # Proud upright torso with broad shoulders
    torso = closed_bezier([
        ((410, 480), (-26, -12), (-54, 46)),
        ((352, 646), (2, -56), (8, 72)),
        ((394, 810), (-36, -24), (56, 28)),
        ((630, 810), (-56, 28), (36, -24)),
        ((672, 646), (-8, 72), (-2, -56)),
        ((614, 480), (54, 46), (26, -12)),
    ], steps=16)
    canvas.fill_poly(torso, rad_grad(496, 560, 220, 290, gold_hi, gold_deep))
    canvas.stroke(torso, 4.2, outline, alpha=0.66, closed=True)

    # Lush feathered cream chest ruff / bib (iconic golden retriever feature!)
    ruff = smooth_closed([
        (430, 470), (594, 470), (626, 526), (608, 578), (622, 608),
        (584, 650), (564, 696), (534, 712), (512, 744), (490, 712),
        (460, 696), (440, 650), (402, 608), (416, 578), (398, 526)
    ], tension=0.22, steps=10)
    canvas.fill_poly(ruff, rad_grad(504, 552, 134, 180, cream_hi, cream_sh))
    # Layered soft feather shading along chest bib
    for fx, fy, fr in [(462, 658, 20), (512, 696, 26), (562, 658, 20), (434, 588, 18), (590, 588, 18)]:
        canvas.ellipse_soft(fx, fy, fr * 1.1, fr * 0.9, (255, 250, 236), alpha=0.55, power=1.7)
    canvas.stroke(ruff, 2.2, (194, 146, 86), alpha=0.38, closed=True)

    # Sculpted curved front shoulders & legs (seamless blend into chest fur, no flat top seam!)
    leg_l = closed_bezier([
        ((418, 568), (0, 0), (-16, 54)),
        ((406, 704), (-4, -36), (4, 52)),
        ((420, 822), (-10, -34), (16, 10)),
        ((476, 822), (-16, 10), (6, -40)),
        ((486, 688), (-4, 54), (4, -44)),
        ((472, 586), (14, 34), (0, 0)),
    ], steps=14)
    canvas.fill_poly(leg_l, rad_grad(434, 672, 68, 160, gold_hi, gold_mid))
    # Only stroke outer & inner sides down to paw — leave top open into shoulder/chest!
    canvas.stroke(leg_l[3:30], 3.8, outline, alpha=0.64, closed=False)
    canvas.stroke(leg_l[30:70], 2.8, outline, alpha=0.40, closed=False)

    leg_r = closed_bezier([
        ((606, 568), (0, 0), (16, 54)),
        ((618, 704), (4, -36), (-4, 52)),
        ((604, 822), (10, -34), (-16, 10)),
        ((548, 822), (16, 10), (-6, -40)),
        ((538, 688), (4, 54), (-4, -44)),
        ((552, 586), (-14, 34), (0, 0)),
    ], steps=14)
    canvas.fill_poly(leg_r, rad_grad(590, 672, 68, 160, gold_hi, gold_mid))
    canvas.stroke(leg_r[3:30], 3.8, outline, alpha=0.64, closed=False)
    canvas.stroke(leg_r[30:70], 2.8, outline, alpha=0.40, closed=False)

    # Plump adorable front paws with curved toe arches
    for px, p_dir in ((446, -1), (578, 1)):
        paw = smooth_closed([
            (px - 44, 838), (px - 34, 814), (px, 808), (px + 34, 814),
            (px + 44, 838), (px + 28, 858), (px, 862), (px - 28, 858)
        ], tension=0.22, steps=10)
        canvas.fill_poly(paw, rad_grad(px - 6, 824, 52, 34, (254, 232, 182), gold_mid))
        canvas.stroke(paw, 3.8, outline, alpha=0.72, closed=True)
        # Soft curved toe dividers
        canvas.stroke(sample_cubic((px - 15, 828), (px - 19, 842), (px - 18, 852), (px - 14, 859), 8, True), 2.6, outline, alpha=0.65)
        canvas.stroke(sample_cubic((px + 15, 828), (px + 19, 842), (px + 18, 852), (px + 14, 859), 8, True), 2.6, outline, alpha=0.65)

    # Warm drop shadow cast by head onto neck ruff
    canvas.ellipse_soft(506, 502, 128, 48, (108, 58, 22), alpha=0.36, power=1.6)

    # Subtle charming head tilt (-5.5 degrees) for maximum puppy personality!
    hcx, hcy = 512, 372
    hang = -0.095
    tf = make_xform(hcx, hcy, hang)

    def tpoly(pts):
        return [tf(x, y) for (x, y) in pts]

    # Floppy velvety golden ears (tapered organic silhouette)
    ear_l_raw = closed_bezier([
        ((396, 282), (24, -18), (-56, 22)),
        ((302, 408), (12, -52), (-14, 56)),
        ((326, 514), (-22, -6), (34, 10)),
        ((382, 464), (-20, 42), (20, -48)),
        ((402, 348), (-8, 48), (6, -34)),
    ], steps=14)
    ear_l = tpoly(ear_l_raw)
    canvas.fill_poly(ear_l, rad_grad(*tf(358, 376), 72, 134, ear_hi, ear_dark))
    canvas.stroke(ear_l, 4.0, outline, alpha=0.72, closed=True)
    # Soft rim light along outer edge of left ear
    ear_l_rim = [tf(x, y) for (x, y) in ear_l_raw[4:22]]
    canvas.stroke(ear_l_rim, 3.0, rim_col, alpha=0.45)

    ear_r_raw = closed_bezier([
        ((628, 282), (-24, -18), (56, 22)),
        ((722, 408), (-12, -52), (14, 56)),
        ((698, 514), (22, -6), (-34, 10)),
        ((642, 464), (20, 42), (-20, -48)),
        ((622, 348), (8, 48), (-6, -34)),
    ], steps=14)
    ear_r = tpoly(ear_r_raw)
    canvas.fill_poly(ear_r, rad_grad(*tf(666, 376), 72, 134, ear_hi, ear_dark))
    canvas.stroke(ear_r, 4.0, outline, alpha=0.72, closed=True)

    # Rounded skull with fluffy golden retriever cheeks & crown
    head_raw = smooth_closed([
        (512, 222), (594, 236), (648, 294), (664, 368), (682, 404),
        (650, 444), (620, 478), (558, 504), (512, 510),
        (466, 504), (404, 478), (374, 444), (342, 404), (360, 368),
        (376, 294), (430, 236)
    ], tension=0.21, steps=12)
    head = tpoly(head_raw)
    canvas.fill_poly(head, rad_grad(*tf(492, 326), 178, 178, gold_hi, gold_mid))
    # Subtle warm rim glow along upper-left crown
    canvas.stroke(head[112:] + head[:24], 4.2, rim_col, alpha=0.52)
    canvas.stroke(head, 4.2, outline, alpha=0.72, closed=True)

    # Soft cheek shading & cute warm blush ovals
    for bx in (418, 606):
        pc = tf(bx, 418)
        canvas.ellipse_soft(pc[0], pc[1], 32, 18, (232, 132, 92), alpha=0.22, power=1.7, rot=hang)

    # Soft curved fluffy crown tuft peeking gently on top of head
    tuft_pts = tpoly(sample_cubic((484, 229), (492, 208), (506, 208), (512, 221), 8, True) +
                     sample_cubic((512, 221), (518, 207), (531, 210), (536, 229), 8, True))
    canvas.fill_poly(tuft_pts, gold_hi)
    canvas.stroke(tuft_pts, 3.0, outline, alpha=0.58)

    # Cream muzzle / plump golden retriever jowls
    muzzle_raw = smooth_closed([
        (512, 368), (566, 376), (602, 414), (596, 464),
        (554, 492), (512, 488), (470, 492), (428, 464), (422, 414), (458, 376)
    ], tension=0.22, steps=10)
    muzzle = tpoly(muzzle_raw)
    canvas.fill_poly(muzzle, rad_grad(*tf(506, 408), 96, 76, cream_hi, cream_sh))
    # Subtle nose-bridge highlight extending between eyes
    bridge = tpoly(ellipse_poly(512, 364, 24, 34))
    canvas.fill_poly(bridge, cream_hi, alpha=0.38)

    # Expressive ASYMMETRIC raised innocent eyebrows ("Who, me?")
    brow_l = tpoly(sample_cubic((406, 314), (428, 290), (456, 286), (478, 304), 12, True))
    brow_r = tpoly(sample_cubic((548, 306), (572, 284), (600, 290), (620, 318), 12, True))
    canvas.stroke_tapered(brow_l, 8.5, 4.5, (142, 82, 26), alpha=0.92)
    canvas.stroke_tapered(brow_r, 4.5, 8.5, (142, 82, 26), alpha=0.92)

    # Wide glossy innocent puppy eyes with peak GUILTY SIDE-EYE looking toward the right!
    for ex in (446, 578):
        ey = 362
        ec = tf(ex, ey)
        # Soft orbital socket warmth
        canvas.ellipse_soft(ec[0], ec[1] + 2, 38, 32, (166, 98, 34), alpha=0.24, power=1.55)
        sclera = tpoly(ellipse_poly(ex, ey, 31, 28))
        canvas.fill_poly(sclera, (254, 251, 246))
        canvas.stroke(sclera, 3.0, outline, alpha=0.82, closed=True)
        # Iris & pupil shifted strongly to the right + slightly up (classic side-eye!)
        ic = tf(ex + 12, ey - 2)
        canvas.circle(ic[0], ic[1], 15.5, (104, 58, 24))
        canvas.circle(ic[0], ic[1], 13.0, (66, 36, 14))
        canvas.circle(ic[0] + 1.5, ic[1], 8.6, (18, 14, 14))
        # Dual crisp glossy catchlights
        canvas.circle(ic[0] - 4.5, ic[1] - 5.2, 4.8, (255, 255, 255))
        canvas.circle(ic[0] + 5.2, ic[1] + 4.4, 2.2, (255, 255, 255), alpha=0.85)
        # Expressive dark upper eyelid curve
        lid = tpoly(sample_cubic((ex - 31, ey - 4), (ex - 16, ey - 31), (ex + 16, ey - 31), (ex + 31, ey - 2), 14, True))
        canvas.stroke_tapered(lid, 3.2, 5.2, (58, 32, 14), alpha=0.92)

    # Rounded dark velvet nose with nostrils & crisp glossy specular highlight
    nose_raw = smooth_closed([
        (474, 404), (512, 392), (550, 404), (542, 434), (512, 448), (482, 434)
    ], tension=0.22, steps=10)
    nose = tpoly(nose_raw)
    canvas.fill_poly(nose, rad_grad(*tf(502, 404), 46, 36, (74, 64, 62), (22, 18, 18)))
    nhi = tf(498, 405)
    canvas.ellipse_soft(nhi[0], nhi[1], 16, 7.5, (255, 255, 255), alpha=0.52, power=1.55, rot=hang - 0.16)
    # Soft nostril indentations
    for nx in (494, 530):
        np = tf(nx, 424)
        canvas.ellipse_soft(np[0], np[1], 7.0, 4.5, (10, 8, 8), alpha=0.72, power=1.3, rot=hang)

    # Small closed innocent "angelic" smile (NO tongue!)
    philtrum = tpoly([(512, 446), (512, 460)])
    canvas.stroke(philtrum, 3.6, outline)
    ml = tpoly(sample_cubic((512, 460), (496, 480), (470, 482), (456, 466), 14, True))
    mr = tpoly(sample_cubic((512, 460), (528, 480), (554, 482), (568, 466), 14, True))
    canvas.stroke(ml, 3.6, outline)
    canvas.stroke(mr, 3.6, outline)
    # Subtle tiny smile corner dimples
    for dx in (454, 570):
        dp = tf(dx, 465)
        canvas.circle(dp[0], dp[1], 2.2, outline, alpha=0.55)

    return tf


# ---------------------------------------------------------------------------
# Main Composition Assembly
# ---------------------------------------------------------------------------

def render_image(out_path):
    rng = random.Random(2026)
    canvas = Canvas(W, H)

    # 1. Warm living room wall, sunlit beam, crooked frame, floor, rug
    draw_room(canvas)

    # 2. Deep teal mid-century sofa with torn cushion cavity & chewed throw pillow
    draw_sofa(canvas)

    # 3. Massive dramatic cushion stuffing erupting from the ripped right sofa cavity
    burst_specs = [
        (718, 456, 78), (788, 446, 66), (664, 412, 62),
        (748, 368, 60), (836, 492, 56), (694, 522, 64),
        (778, 534, 58), (824, 386, 48), (648, 496, 54),
        (706, 312, 42), (796, 316, 38), (882, 434, 34),
        (612, 364, 42),
    ]
    for px, py, ps in burst_specs:
        draw_fluff(canvas, px, py, ps, rng, shadow_alpha=0.14, wisps=True, cool_shift=rng.randint(0, 6))

    # 4. Proud hero golden retriever with subtle head tilt & guilty side-eye
    head_tf = draw_dog(canvas)

    # 5. Deep layered snowdrifts of exploded fluff blanketing the rug & floor
    draw_fluff_mass(canvas, 224, 836, 118, 28, rng, count=6, base_scale=46)
    draw_fluff_mass(canvas, 816, 832, 126, 28, rng, count=6, base_scale=48)
    draw_fluff_mass(canvas, 174, 928, 152, 34, rng, count=7, base_scale=56)
    draw_fluff_mass(canvas, 858, 926, 148, 34, rng, count=7, base_scale=56)
    # Framing foreground puffs nestled near dog's paws
    fg_puffs = [
        (366, 902, 42), (402, 956, 36), (512, 948, 38),
        (622, 952, 38), (664, 896, 44), (456, 984, 32),
        (568, 982, 34), (724, 782, 34), (274, 774, 32),
        (896, 776, 34), (118, 796, 32),
    ]
    for px, py, ps in fg_puffs:
        draw_fluff(canvas, px, py, ps, rng, shadow_alpha=0.22, wisps=True, cool_shift=rng.randint(2, 8), flat_bottom=True)

    # 6. Torn teal cushion fabric scrap + white care tag near left front paw (prime evidence!)
    scx, scy = 324, 852
    canvas.ellipse_soft(scx + 6, scy + 24, 52, 18, (48, 28, 18), alpha=0.35, power=1.6)
    scrap = [(274, 846), (336, 818), (376, 846), (362, 876), (318, 886), (288, 868)]
    canvas.fill_poly(scrap, lin_grad(280, 820, 365, 882, (58, 142, 140), (24, 78, 82)))
    canvas.stroke(scrap, 3.0, (12, 44, 48), closed=True)
    # White care label sticking out of the torn scrap
    tag = [(356, 834), (388, 824), (394, 842), (362, 852)]
    canvas.fill_poly(tag, (250, 245, 232))
    canvas.stroke(tag, 1.8, (158, 148, 132), closed=True)
    canvas.stroke([(366, 838), (382, 833)], 1.6, (164, 154, 138))

    # 7. Incriminating fluff stuck directly ON the dog (using tilted head transform!)
    fluff_crown = head_tf(552, 236)
    draw_fluff(canvas, fluff_crown[0], fluff_crown[1], 23, rng, shadow_alpha=0.14, wisps=True)
    fluff_ear_l = head_tf(336, 368)
    draw_fluff(canvas, fluff_ear_l[0], fluff_ear_l[1], 19, rng, shadow_alpha=0.14, wisps=True)
    fluff_ear_r = head_tf(684, 424)
    draw_fluff(canvas, fluff_ear_r[0], fluff_ear_r[1], 18, rng, shadow_alpha=0.14, wisps=True)
    # Iconic tiny tuft perched delicately on top-left edge of the nose!
    fluff_nose = head_tf(488, 392)
    draw_fluff(canvas, fluff_nose[0], fluff_nose[1], 11.5, rng, shadow_alpha=0.20, wisps=True)
    # Chest ruff & left front paw evidence
    draw_fluff(canvas, 536, 594, 19, rng, shadow_alpha=0.12, wisps=True)
    draw_fluff(canvas, 444, 822, 13.5, rng, shadow_alpha=0.14, wisps=True)

    # 8. Floating mid-air fluff puffs drifting through the sunlit room
    air_puffs = [
        (146, 336, 20), (242, 408, 14), (96, 514, 18),
        (322, 178, 16), (626, 154, 14), (792, 198, 22),
        (884, 272, 18), (924, 376, 15), (938, 616, 19),
        (96, 672, 16), (402, 126, 12), (712, 118, 13),
    ]
    for px, py, ps in air_puffs:
        draw_fluff(canvas, px, py, ps, rng, shadow_alpha=0.0, wisps=True, cool_shift=4)

    # 9. Soft sunlit portrait glow & warm edge vignette
    canvas.additive_glow(450, 290, 420, 340, (255, 226, 168), alpha=0.07, power=2.2)
    canvas.apply_vignette(0.28, warm_tint=True)

    save_png(out_path, W, H, canvas.buf)


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "entry.png")
    render_image(out_path)


if __name__ == "__main__":
    main()
