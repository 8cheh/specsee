"""Numba spectral ray kernel for the mirror and the tilted polymer slab.

Each camera ray carries a deterministic split: a film face sends one child
into reflection and one into transmission. The mirror stays specular.
Cube and table hits are Lambertian and are lit by one point lamp, with a
shadow ray that is attenuated when it crosses the slab.
"""
from __future__ import annotations

import numpy as np
from numba import njit

EPS = 1e-4
STACK = 48
KIND_DIRECT = 0
KIND_BARE = 1
KIND_FILM = 2
KIND_THROUGH = 3
KIND_TABLE = 4
KIND_SKY = 5
KIND_OTHER = 6

# Ordered optical interaction events packed into 2-bit slots on each ray.
EV_MIRROR = 1
EV_FILM_REFLECT = 2
EV_FILM_TRANSMIT = 3


@njit(cache=True)
def _append_event(seq, seq_len, event):
    if seq_len >= 30:
        return seq, seq_len
    return (seq << 2) | event, seq_len + 1


@njit(cache=True)
def classify_cube_path(path_seq, path_len):
    """Classify a camera-to-cube ray from its ordered interaction sequence.

    - empty sequence -> KIND_DIRECT
    - mirror reflection(s) only -> KIND_BARE
    - film reflection(s) only (front or back surface) -> KIND_FILM
    - mirror reflection(s) combined with film transmission(s) and no film
      reflection -> KIND_THROUGH
    - any other combination (e.g. film reflection followed by mirror, or
      direct transmission through the film without mirror) -> KIND_OTHER
    """
    if path_len == 0:
        return KIND_DIRECT
    saw_mirror = False
    saw_film_reflect = False
    saw_film_transmit = False
    for i in range(path_len):
        shift = (path_len - 1 - i) * 2
        ev = (path_seq >> shift) & 3
        if ev == EV_MIRROR:
            saw_mirror = True
        elif ev == EV_FILM_REFLECT:
            saw_film_reflect = True
        elif ev == EV_FILM_TRANSMIT:
            saw_film_transmit = True
    if saw_mirror and (not saw_film_reflect) and (not saw_film_transmit):
        return KIND_BARE
    if saw_film_reflect and (not saw_mirror) and (not saw_film_transmit):
        return KIND_FILM
    if saw_mirror and saw_film_transmit and (not saw_film_reflect):
        return KIND_THROUGH
    return KIND_OTHER


@njit(cache=True)
def _dot(ax, ay, az, bx, by, bz):
    return ax * bx + ay * by + az * bz


@njit(cache=True)
def _norm3(x, y, z):
    n = np.sqrt(x * x + y * y + z * z)
    if n < 1e-15:
        return x, y, z
    return x / n, y / n, z / n


@njit(cache=True)
def plane_hit(ox, oy, oz, dx, dy, dz, px, py, pz, nx, ny, nz, ux, uy, uz, vx, vy, vz, half_u, half_v):
    denom = _dot(dx, dy, dz, nx, ny, nz)
    if abs(denom) < 1e-8:
        return np.inf
    t = _dot(px - ox, py - oy, pz - oz, nx, ny, nz) / denom
    if t <= EPS:
        return np.inf
    hx = ox + dx * t - px
    hy = oy + dy * t - py
    hz = oz + dz * t - pz
    if abs(_dot(hx, hy, hz, ux, uy, uz)) <= half_u and abs(_dot(hx, hy, hz, vx, vy, vz)) <= half_v:
        return t
    return np.inf


@njit(cache=True)
def cube_hit(ox, oy, oz, dx, dy, dz, xmin, ymin, zmin, xmax, ymax, zmax):
    tmin = -1e30
    tmax = 1e30
    axis = 0
    sign = 1.0
    for a in range(3):
        if a == 0:
            o, d, b0, b1 = ox, dx, xmin, xmax
        elif a == 1:
            o, d, b0, b1 = oy, dy, ymin, ymax
        else:
            o, d, b0, b1 = oz, dz, zmin, zmax
        if abs(d) < 1e-12:
            if o < b0 or o > b1:
                return np.inf, 0.0, 0.0, 0.0
            continue
        t1 = (b0 - o) / d
        t2 = (b1 - o) / d
        if t1 < t2:
            t_near, t_far, near_sign = t1, t2, -1.0
        else:
            t_near, t_far, near_sign = t2, t1, 1.0
        if t_near > tmin:
            tmin = t_near
            axis = a
            sign = near_sign
        if t_far < tmax:
            tmax = t_far
        if tmax < tmin:
            return np.inf, 0.0, 0.0, 0.0
    if tmin <= EPS or tmax < tmin:
        return np.inf, 0.0, 0.0, 0.0
    nx = 0.0
    ny = 0.0
    nz = 0.0
    if axis == 0:
        nx = sign
    elif axis == 1:
        ny = sign
    else:
        nz = sign
    return tmin, nx, ny, nz


@njit(cache=True)
def table_hit(ox, oy, oz, dx, dy, dz):
    if dz >= -1e-12:
        return np.inf
    t = -oz / dz
    if t <= EPS:
        return np.inf
    hx = ox + dx * t
    hy = oy + dy * t
    if hy > 0.0 and abs(hx) < 420.0 and hy < 920.0:
        return t
    return np.inf


@njit(cache=True)
def fresnel_dielectric(n1, n2, cos_i, cos_t):
    rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t + 1e-15)
    rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t + 1e-15)
    return 0.5 * (rs * rs + rp * rp)


@njit(cache=True)
def fresnel_conductor(cos_i, n, k):
    if cos_i < 0.0:
        cos_i = 0.0
    if cos_i > 1.0:
        cos_i = 1.0
    cos2 = cos_i * cos_i
    sin2 = 1.0 - cos2
    n2 = n * n
    k2 = k * k
    t0 = n2 - k2 - sin2
    a2b2 = np.sqrt(t0 * t0 + 4.0 * n2 * k2)
    t1 = a2b2 + cos2
    a = np.sqrt(max(0.5 * (a2b2 + t0), 0.0))
    t2 = 2.0 * a * cos_i
    rs = (t1 - t2) / max(t1 + t2, 1e-15)
    t3 = cos2 * a2b2 + sin2 * sin2
    t4 = t2 * sin2
    rp = rs * (t3 - t4) / max(t3 + t4, 1e-15)
    return 0.5 * (rs + rp)


@njit(cache=True)
def refract(dx, dy, dz, nx, ny, nz, n1, n2):
    cos_i = -_dot(dx, dy, dz, nx, ny, nz)
    eta = n1 / n2
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        return 0.0, 0.0, 0.0, True, cos_i, 0.0
    cos_t = np.sqrt(max(0.0, 1.0 - sin2_t))
    tx = eta * dx + (eta * cos_i - cos_t) * nx
    ty = eta * dy + (eta * cos_i - cos_t) * ny
    tz = eta * dz + (eta * cos_i - cos_t) * nz
    tx, ty, tz = _norm3(tx, ty, tz)
    return tx, ty, tz, False, cos_i, cos_t


@njit(cache=True)
def reflect(dx, dy, dz, nx, ny, nz):
    scale = 2.0 * _dot(dx, dy, dz, nx, ny, nz)
    return _norm3(dx - scale * nx, dy - scale * ny, dz - scale * nz)


@njit(cache=True)
def film_face_hit(ox, oy, oz, dx, dy, dz, geom):
    """Return t, face index. geom packs front/back/edges."""
    best = np.inf
    face = -1
    # front, back, +u, -u, +v, -v
    for i in range(6):
        base = i * 15
        t = plane_hit(
            ox, oy, oz, dx, dy, dz,
            geom[base], geom[base + 1], geom[base + 2],
            geom[base + 3], geom[base + 4], geom[base + 5],
            geom[base + 6], geom[base + 7], geom[base + 8],
            geom[base + 9], geom[base + 10], geom[base + 11],
            geom[base + 12], geom[base + 13],
        )
        if t < best:
            best = t
            face = i
    return best, face


@njit(cache=True)
def shadow_transmittance(hx, hy, hz, lx, ly, lz, geom, cube, n_film, alpha_per_mm):
    """Lamp visibility. Opaque cube blocks. The slab attenuates by Fresnel and bulk loss."""
    dx = lx - hx
    dy = ly - hy
    dz = lz - hz
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-6:
        return 1.0
    dx /= dist
    dy /= dist
    dz /= dist
    # Start just off the surface.
    ox = hx + dx * EPS
    oy = hy + dy * EPS
    oz = hz + dz * EPS
    remain = dist - 2.0 * EPS
    trans = 1.0
    inside = False
    for _ in range(6):
        t_cube, _, _, _ = cube_hit(ox, oy, oz, dx, dy, dz, cube[0], cube[1], cube[2], cube[3], cube[4], cube[5])
        t_film, face = film_face_hit(ox, oy, oz, dx, dy, dz, geom)
        t_hit = t_cube
        hit_film = False
        if t_film < t_hit:
            t_hit = t_film
            hit_film = True
        if not np.isfinite(t_hit) or t_hit >= remain:
            break
        if not hit_film:
            return 0.0
        base = face * 15
        nx = geom[base + 3]
        ny = geom[base + 4]
        nz = geom[base + 5]
        if _dot(dx, dy, dz, nx, ny, nz) > 0.0:
            nx = -nx
            ny = -ny
            nz = -nz
        n1 = n_film if inside else 1.0
        n2 = 1.0 if inside else n_film
        tx, ty, tz, tir, cos_i, cos_t = refract(dx, dy, dz, nx, ny, nz, n1, n2)
        if tir:
            return 0.0
        reflectance = fresnel_dielectric(n1, n2, cos_i, cos_t)
        trans *= max(0.0, 1.0 - reflectance)
        step = t_hit
        if inside:
            trans *= np.exp(-alpha_per_mm * step)
        inside = not inside
        ox = ox + dx * t_hit + tx * EPS
        oy = oy + dy * t_hit + ty * EPS
        oz = oz + dz * t_hit + tz * EPS
        # After refraction the remaining distance is approximate; stop if we left the lamp side.
        dx, dy, dz = tx, ty, tz
        remain -= t_hit
        if trans < 1e-4:
            return 0.0
    return trans


@njit(cache=True)
def lambert_shade(hx, hy, hz, nx, ny, nz, lx, ly, lz, geom, cube, n_film, alpha_per_mm):
    dx = lx - hx
    dy = ly - hy
    dz = lz - hz
    dist2 = dx * dx + dy * dy + dz * dz
    dist = np.sqrt(dist2)
    if dist < 1e-6:
        return 0.18
    dx /= dist
    dy /= dist
    dz /= dist
    cosine = _dot(nx, ny, nz, dx, dy, dz)
    ambient = 0.16
    if cosine <= 0.0:
        return ambient
    vis = shadow_transmittance(hx + nx * EPS, hy + ny * EPS, hz + nz * EPS, lx, ly, lz, geom, cube, n_film, alpha_per_mm)
    # Inverse-square, scaled so the default lamp distance stays near 1.
    falloff = 180000.0 / max(dist2, 1.0)
    return ambient + cosine * vis * falloff


@njit(cache=True)
def trace_wavelength(
    origins, directions,
    geom, cube, mirror,
    light, n_film, al_n, al_k, alpha_per_mm,
    max_depth, throughput_min,
):
    count = origins.shape[0]
    # Keep a generous minimum buffer so single-pixel probes never truncate deep film trees.
    cap = max(count * 8, 256)
    out_pixel = np.empty(cap, dtype=np.int32)
    out_weight = np.empty(cap, dtype=np.float64)
    out_length = np.empty(cap, dtype=np.float64)
    out_cross = np.empty(cap, dtype=np.float64)
    out_kind = np.empty(cap, dtype=np.int8)
    out_shade = np.empty(cap, dtype=np.float64)
    out_hx = np.empty(cap, dtype=np.float64)
    out_hy = np.empty(cap, dtype=np.float64)
    out_hz = np.empty(cap, dtype=np.float64)
    recorded = 0

    stack_ox = np.empty(STACK)
    stack_oy = np.empty(STACK)
    stack_oz = np.empty(STACK)
    stack_dx = np.empty(STACK)
    stack_dy = np.empty(STACK)
    stack_dz = np.empty(STACK)
    stack_w = np.empty(STACK)
    stack_len = np.empty(STACK)
    stack_cross = np.empty(STACK)
    stack_inside = np.empty(STACK, dtype=np.uint8)
    stack_seq = np.empty(STACK, dtype=np.int64)
    stack_seq_len = np.empty(STACK, dtype=np.int8)
    stack_enter_face = np.empty(STACK, dtype=np.int8)
    stack_slab_reflected = np.empty(STACK, dtype=np.uint8)
    stack_depth = np.empty(STACK, dtype=np.int16)

    mx, my, mz = mirror[0], mirror[1], mirror[2]
    mnx, mny, mnz = mirror[3], mirror[4], mirror[5]
    mux, muy, muz = mirror[6], mirror[7], mirror[8]
    mvx, mvy, mvz = mirror[9], mirror[10], mirror[11]
    mhu, mhv = mirror[12], mirror[13]
    lx, ly, lz = light[0], light[1], light[2]

    for pixel in range(count):
        stack_ox[0] = origins[pixel, 0]
        stack_oy[0] = origins[pixel, 1]
        stack_oz[0] = origins[pixel, 2]
        stack_dx[0] = directions[pixel, 0]
        stack_dy[0] = directions[pixel, 1]
        stack_dz[0] = directions[pixel, 2]
        stack_w[0] = 1.0
        stack_len[0] = 0.0
        stack_cross[0] = 0.0
        stack_inside[0] = 0
        stack_seq[0] = 0
        stack_seq_len[0] = 0
        stack_enter_face[0] = -1
        stack_slab_reflected[0] = 0
        stack_depth[0] = 0
        top = 1

        while top > 0:
            top -= 1
            ox = stack_ox[top]
            oy = stack_oy[top]
            oz = stack_oz[top]
            dx = stack_dx[top]
            dy = stack_dy[top]
            dz = stack_dz[top]
            weight = stack_w[top]
            length = stack_len[top]
            crossings = stack_cross[top]
            inside = stack_inside[top] == 1
            seq = stack_seq[top]
            seq_len = stack_seq_len[top]
            enter_face = stack_enter_face[top]
            slab_reflected = stack_slab_reflected[top] == 1
            depth = stack_depth[top]
            if weight < throughput_min or depth > max_depth:
                continue

            t_film, face = film_face_hit(ox, oy, oz, dx, dy, dz, geom)
            t_mirror = plane_hit(ox, oy, oz, dx, dy, dz, mx, my, mz, mnx, mny, mnz, mux, muy, muz, mvx, mvy, mvz, mhu, mhv)
            t_cube, cnx, cny, cnz = cube_hit(ox, oy, oz, dx, dy, dz, cube[0], cube[1], cube[2], cube[3], cube[4], cube[5])
            t_table = table_hit(ox, oy, oz, dx, dy, dz)

            t_hit = t_film
            which = 0
            if t_mirror < t_hit:
                t_hit = t_mirror
                which = 1
            if t_cube < t_hit:
                t_hit = t_cube
                which = 2
            if t_table < t_hit:
                t_hit = t_table
                which = 3

            if not np.isfinite(t_hit):
                if recorded < cap:
                    # Soft room: brighter toward the ceiling, so the mirror is not a black hole.
                    sky = 0.045 + 0.035 * max(dz, 0.0)
                    out_pixel[recorded] = pixel
                    out_weight[recorded] = weight
                    out_length[recorded] = length
                    out_cross[recorded] = crossings
                    out_kind[recorded] = KIND_SKY
                    out_shade[recorded] = sky
                    out_hx[recorded] = dx
                    out_hy[recorded] = dy
                    out_hz[recorded] = dz
                    recorded += 1
                continue

            hx = ox + dx * t_hit
            hy = oy + dy * t_hit
            hz = oz + dz * t_hit
            if inside:
                length += t_hit

            if which == 2 or which == 3:
                if recorded >= cap:
                    continue
                if which == 2:
                    shade = lambert_shade(hx, hy, hz, cnx, cny, cnz, lx, ly, lz, geom, cube, n_film, alpha_per_mm)
                    if inside:
                        kind = KIND_OTHER
                    else:
                        kind = classify_cube_path(seq, seq_len)
                    nx, ny, nz = cnx, cny, cnz
                else:
                    shade = lambert_shade(hx, hy, hz, 0.0, 0.0, 1.0, lx, ly, lz, geom, cube, n_film, alpha_per_mm)
                    kind = KIND_TABLE
                    nx, ny, nz = 0.0, 0.0, 1.0
                out_pixel[recorded] = pixel
                out_weight[recorded] = weight
                out_length[recorded] = length
                out_cross[recorded] = crossings
                out_kind[recorded] = kind
                out_shade[recorded] = shade
                out_hx[recorded] = hx
                out_hy[recorded] = hy
                out_hz[recorded] = hz
                recorded += 1
                continue

            if which == 1:
                cos_i = abs(_dot(dx, dy, dz, mnx, mny, mnz))
                reflectance = fresnel_conductor(cos_i, al_n, al_k)
                rx, ry, rz = reflect(dx, dy, dz, mnx, mny, mnz)
                if top < STACK:
                    next_seq, next_len = _append_event(seq, seq_len, EV_MIRROR)
                    stack_ox[top] = hx + rx * EPS
                    stack_oy[top] = hy + ry * EPS
                    stack_oz[top] = hz + rz * EPS
                    stack_dx[top] = rx
                    stack_dy[top] = ry
                    stack_dz[top] = rz
                    stack_w[top] = weight * reflectance
                    stack_len[top] = length
                    stack_cross[top] = crossings
                    stack_inside[top] = 1 if inside else 0
                    stack_seq[top] = next_seq
                    stack_seq_len[top] = next_len
                    stack_enter_face[top] = enter_face
                    stack_slab_reflected[top] = 1 if slab_reflected else 0
                    stack_depth[top] = depth + 1
                    top += 1
                continue

            # Film face: split into reflection and transmission.
            base = face * 15
            nx = geom[base + 3]
            ny = geom[base + 4]
            nz = geom[base + 5]
            if _dot(dx, dy, dz, nx, ny, nz) > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
            n1 = n_film if inside else 1.0
            n2 = 1.0 if inside else n_film
            tx, ty, tz, tir, cos_i, cos_t = refract(dx, dy, dz, nx, ny, nz, n1, n2)
            reflectance = 1.0 if tir else fresnel_dielectric(n1, n2, cos_i, cos_t)
            rx, ry, rz = reflect(dx, dy, dz, nx, ny, nz)
            if top < STACK:
                if inside:
                    refl_seq, refl_len = seq, seq_len
                    refl_enter = enter_face
                    refl_internal = 1
                    refl_cross = crossings + 1.0
                else:
                    refl_seq, refl_len = _append_event(seq, seq_len, EV_FILM_REFLECT)
                    refl_enter = -1
                    refl_internal = 0
                    refl_cross = crossings
                stack_ox[top] = hx + rx * EPS
                stack_oy[top] = hy + ry * EPS
                stack_oz[top] = hz + rz * EPS
                stack_dx[top] = rx
                stack_dy[top] = ry
                stack_dz[top] = rz
                stack_w[top] = weight * reflectance
                stack_len[top] = length
                stack_cross[top] = refl_cross
                stack_inside[top] = 1 if inside else 0
                stack_seq[top] = refl_seq
                stack_seq_len[top] = refl_len
                stack_enter_face[top] = refl_enter
                stack_slab_reflected[top] = refl_internal
                stack_depth[top] = depth + 1
                top += 1
            if (not tir) and reflectance < 0.999 and top < STACK:
                # Radiance scales by (n_i / n_t)^2. A parallel slab enters and leaves, so the factors cancel.
                radiance_scale = (n1 / n2) * (n1 / n2)
                next_cross = crossings + (1.0 if inside else 0.0)
                if inside:
                    if face == enter_face:
                        ev = EV_FILM_REFLECT
                    elif enter_face <= 1 and face <= 1:
                        ev = EV_FILM_TRANSMIT
                    elif slab_reflected:
                        ev = EV_FILM_REFLECT
                    else:
                        ev = EV_FILM_TRANSMIT
                    tr_seq, tr_len = _append_event(seq, seq_len, ev)
                    tr_enter = -1
                    tr_internal = 0
                else:
                    tr_seq, tr_len = seq, seq_len
                    tr_enter = face
                    tr_internal = 0
                stack_ox[top] = hx + tx * EPS
                stack_oy[top] = hy + ty * EPS
                stack_oz[top] = hz + tz * EPS
                stack_dx[top] = tx
                stack_dy[top] = ty
                stack_dz[top] = tz
                stack_w[top] = weight * (1.0 - reflectance) * radiance_scale
                stack_len[top] = length
                stack_cross[top] = next_cross
                stack_inside[top] = 0 if inside else 1
                stack_seq[top] = tr_seq
                stack_seq_len[top] = tr_len
                stack_enter_face[top] = tr_enter
                stack_slab_reflected[top] = tr_internal
                stack_depth[top] = depth + 1
                top += 1

    return (
        out_pixel[:recorded],
        out_weight[:recorded],
        out_length[:recorded],
        out_cross[:recorded],
        out_kind[:recorded],
        out_shade[:recorded],
        out_hx[:recorded],
        out_hy[:recorded],
        out_hz[:recorded],
    )


def pack_film_geom(normal, axis_u, axis_v, front, back, half_u, half_v, half_t):
    center = 0.5 * (front + back)
    faces = [
        (front, normal, axis_u, axis_v, half_u, half_v),
        (back, normal, axis_u, axis_v, half_u, half_v),
        (center + axis_u * half_u, axis_u, axis_v, normal, half_v, half_t),
        (center - axis_u * half_u, -axis_u, axis_v, normal, half_v, half_t),
        (center + axis_v * half_v, axis_v, axis_u, normal, half_u, half_t),
        (center - axis_v * half_v, -axis_v, axis_u, normal, half_u, half_t),
    ]
    geom = np.zeros(6 * 15, dtype=np.float64)
    for i, (point, nrm, u, v, hu, hv) in enumerate(faces):
        base = i * 15
        geom[base:base + 3] = point
        geom[base + 3:base + 6] = nrm
        geom[base + 6:base + 9] = u
        geom[base + 9:base + 12] = v
        geom[base + 12] = hu
        geom[base + 13] = hv
    return geom
