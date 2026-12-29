#!/usr/bin/env python3
"""MATH-25 numerical verification script (Python 3.9+ stdlib only).

Covers six self-contained experiments matching every number in
book/25-number-theory-finite-fields-and-coding.md and its six SVG figures:
  1. Extended Euclidean algorithm, modular inverse, and CRT RSA decryption speedup.
  2. RSA Euler/Carmichael correctness on all residues and NIST SP 800-57 key-size ratios.
  3. Prime-field elliptic curve E(F_97) group law, Hasse bound, ECDH, and BSGS complexity.
  4. GF(2)[x] polynomial arithmetic, IEEE 802.3 CRC-32 & CRC-32C error-detection boundaries.
  5. GF(2^8) construction via AES polynomial 0x11B vs reducible 0x101 zero-divisor collapse.
  6. Reed-Solomon RS(6,3) Cauchy matrix coding, Plank 1997 matrix singularity check,
     exhaustive 84/84 erasure recovery, and storage/durability/repair-I/O trade-offs.
"""

from __future__ import annotations

import itertools
import math
import random
import zlib
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Experiment 1: Extended Euclidean Algorithm, Modular Inverse & CRT Speedup
# ---------------------------------------------------------------------------

def egcd(a: int, b: int) -> Tuple[int, int, int]:
    """Return (g, x, y) such that a*x + b*y = g = gcd(a, b)."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def modinv(a: int, m: int) -> int:
    """Return modular inverse a^{-1} mod m, raising ValueError if gcd(a, m) != 1."""
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise ValueError(f"No inverse for {a} mod {m} (gcd={g})")
    return x % m


def crt_solve(remainders: Sequence[int], moduli: Sequence[int]) -> Tuple[int, int]:
    """Solve x == r_i (mod m_i) for pairwise coprime moduli via CRT.

    Returns (x_unique mod M, M).
    """
    total_mod = 1
    for m in moduli:
        total_mod *= m
    x = 0
    for r_i, m_i in zip(remainders, moduli):
        partial = total_mod // m_i
        inv = modinv(partial, m_i)
        x = (x + r_i * partial * inv) % total_mod
    return x, total_mod


def modexp_count(base: int, exp: int, mod: int) -> Tuple[int, int, int]:
    """Square-and-multiply modular exponentiation returning (result, squarings, mults)."""
    res = 1 % mod
    b = base % mod
    sq, mul = 0, 0
    bits = bin(exp)[2:]
    for idx, bit in enumerate(bits):
        if idx > 0:
            res = (res * res) % mod
            sq += 1
        if bit == "1":
            res = (res * b) % mod
            mul += 1
    return res, sq, mul


def exp1_egcd_crt_rsa_speedup() -> Dict[str, object]:
    """Verify Bezout identity, CRT solver, and Garner RSA-CRT ~4x bit-operation speedup.

    Formula:
      Schoolbook k-bit modular multiplication costs ~ k^2 bit-ops.
      Direct RSA decryption c^d mod N performs ~ 1.5*k modular multiplications of width k
      => cost ~ 1.5 * k^3.
      CRT splits into c^{d_p} mod p and c^{d_q} mod q with width k/2 each
      => cost ~ 2 * 1.5 * (k/2)^3 = (1/4) * 1.5 * k^3 (theoretical 4.00x speedup).
    Source: RFC 8017 (PKCS #1 v2.2) Garner CRT algorithm & Shoup (2009).
    """
    g, x, y = egcd(65537, 3120)
    assert g == 1 and 65537 * x + 3120 * y == 1
    inv_65537 = x % 3120

    # Classic Sunzi CRT system: x == 2 (mod 3), 3 (mod 5), 2 (mod 7)
    sunzi_x, sunzi_M = crt_solve([2, 3, 2], [3, 5, 7])
    assert sunzi_x == 23 and sunzi_M == 105

    # Exact bit-operation model & Garner verification on a 256-bit synthetic RSA modulus
    # Two deterministic primes of 128 bits each (verified prime by deterministic Miller-Rabin)
    def is_probable_prime(n: int) -> bool:
        if n < 2:
            return False
        small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        if n in small:
            return True
        if any(n % p == 0 for p in small):
            return False
        d, s = n - 1, 0
        while d % 2 == 0:
            d //= 2
            s += 1
        for a in small:
            v = pow(a, d, n)
            if v == 1 or v == n - 1:
                continue
            for _ in range(s - 1):
                v = (v * v) % n
                if v == n - 1:
                    break
            else:
                return False
        return True

    def next_prime(start: int) -> int:
        cand = start | 1
        while not is_probable_prime(cand):
            cand += 2
        return cand

    # Measure exact schoolbook bit-op speedup across RSA bit sizes 512..4096
    e = 65537
    rows = []
    for k in [512, 1024, 2048, 3072, 4096]:
        half = k // 2
        p = next_prime((1 << (half - 1)) + (1 << (half - 3)) + 17)
        q = next_prime((1 << (half - 1)) + (1 << (half - 2)) + 99)
        N = p * q
        phi = (p - 1) * (q - 1)
        d = modinv(e, phi)
        dp = d % (p - 1)
        dq = d % (q - 1)
        q_inv = modinv(q, p)

        # Verify Garner CRT matches direct decryption on a test message
        m = (1 << (half - 5)) + 123456789
        c = pow(m, e, N)
        m_direct = pow(c, d, N)
        m1 = pow(c % p, dp, p)
        m2 = pow(c % q, dq, q)
        h = (q_inv * (m1 - m2)) % p
        m_crt = m2 + h * q
        assert m_direct == m and m_crt == m

        # Exact schoolbook multiplication count (squarings + mults) and bit-ops (count * width^2)
        n_bits = N.bit_length()
        p_bits = p.bit_length()
        q_bits = q.bit_length()
        d_ops = (d.bit_length() - 1) + bin(d).count("1")
        dp_ops = (dp.bit_length() - 1) + bin(dp).count("1")
        dq_ops = (dq.bit_length() - 1) + bin(dq).count("1")
        direct_bitops = d_ops * (n_bits ** 2)
        # Garner adds 1 mod-mult of width p_bits plus 1 mult of width p_bits*q_bits
        crt_bitops = dp_ops * (p_bits ** 2) + dq_ops * (q_bits ** 2) + 2 * (p_bits * q_bits)
        speedup = direct_bitops / crt_bitops
        rows.append({
            "k": k,
            "n_bits": n_bits,
            "d_ops": d_ops,
            "crt_half_ops": dp_ops + dq_ops,
            "direct_M_bitops": direct_bitops / 1e6,
            "crt_M_bitops": crt_bitops / 1e6,
            "speedup": speedup,
        })

    return {
        "egcd_65537_3120": (g, x, y, inv_65537),
        "sunzi": (sunzi_x, sunzi_M),
        "crt_speedup_rows": rows,
    }


# ---------------------------------------------------------------------------
# Experiment 2: RSA Full-Residue Correctness, Carmichael lambda & NIST Table
# ---------------------------------------------------------------------------

def exp2_rsa_and_security_strength() -> Dict[str, object]:
    """Verify RSA m^{ed} == m (mod N) for ALL m in [0, N-1] including gcd(m, N) > 1.

    Parameters:
      p = 61, q = 53 => N = 3233, phi(N) = 3120, lambda(N) = lcm(60, 52) = 780.
      e = 17 => d_phi = 2753, d_lambda = 413.
    Also tabulates NIST SP 800-57 Part 1 Rev. 5 Table 2 equivalent security strengths
    for symmetric / RSA (IFC) / ECC (ECC) bit lengths.
    """
    p, q = 61, 53
    N = p * q
    phi = (p - 1) * (q - 1)
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    e = 17
    d_phi = modinv(e, phi)
    d_lam = modinv(e, lam)

    # Check every single residue m in 0..N-1 (coprime AND non-coprime!)
    ok_phi = 0
    ok_lam = 0
    non_coprime_count = 0
    for m in range(N):
        if math.gcd(m, N) > 1:
            non_coprime_count += 1
        c = pow(m, e, N)
        if pow(c, d_phi, N) == m:
            ok_phi += 1
        if pow(c, d_lam, N) == m:
            ok_lam += 1
    assert ok_phi == N and ok_lam == N

    # Square-and-multiply step trace for m=65, e=17, d_phi=2753
    c65, sq_e, mul_e = modexp_count(65, e, N)
    m65, sq_d, mul_d = modexp_count(c65, d_phi, N)
    assert c65 == 2790 and m65 == 65

    # NIST SP 800-57 Part 1 Rev. 5 Table 2 (Comparable strengths)
    # (security_bits, rsa_bits, ecc_min_bits)
    nist_table = [
        (80, 1024, 160),
        (112, 2048, 224),
        (128, 3072, 256),
        (192, 7680, 384),
        (256, 15360, 512),
    ]
    nist_rows = [
        {
            "sec_bits": s,
            "rsa_bits": r,
            "ecc_bits": ec,
            "ratio": r / ec,
        }
        for s, r, ec in nist_table
    ]
    return {
        "p": p,
        "q": q,
        "N": N,
        "phi": phi,
        "lambda": lam,
        "e": e,
        "d_phi": d_phi,
        "d_lam": d_lam,
        "all_residues_ok": ok_phi,
        "non_coprime_count": non_coprime_count,
        "trace_m65": {"c": c65, "sq_e": sq_e, "mul_e": mul_e, "sq_d": sq_d, "mul_d": mul_d},
        "nist_rows": nist_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Prime-Field Elliptic Curve E(F_97), Hasse Bound, ECDH & BSGS
# ---------------------------------------------------------------------------

Point = Optional[Tuple[int, int]]


def ec_add(P: Point, Q: Point, a: int, p: int) -> Point:
    """Chord-and-tangent addition on y^2 = x^3 + a*x + b (mod p)."""
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        lam = ((3 * x1 * x1 + a) * modinv(2 * y1, p)) % p
    else:
        lam = ((y2 - y1) * modinv(x2 - x1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_mul(k: int, P: Point, a: int, p: int) -> Tuple[Point, int, int]:
    """Double-and-add scalar multiplication returning (k*P, doublings, additions)."""
    result: Point = None
    addend = P
    dbls, adds = 0, 0
    first = True
    for bit in bin(k)[2:]:
        if not first:
            result = ec_add(result, result, a, p)
            dbls += 1
        first = False
        if bit == "1":
            if result is not None:
                adds += 1
            result = ec_add(result, addend, a, p)
    return result, dbls, adds


def exp3_elliptic_curve_ecdh() -> Dict[str, object]:
    """Enumerate E(F_97): y^2 = x^3 + 3x + 2 (mod 97) of prime order 103, check Hasse, ECDH & BSGS.

    Formula:
      Discriminant Delta = -16 * (4a^3 + 27b^2) mod p != 0 ensures non-singularity.
      Hasse Theorem: | #E(F_p) - (p + 1) | <= 2 * sqrt(p).
      Prime order n = 103 != p avoids both small-subgroup attacks and Smart's anomalous attack.
      ECDH: Alice picks a -> A = aG; Bob picks b -> B = bG; shared S = aB = bA = (ab)G.
    Source: Miller (1985), Koblitz (1987), SEC 2 v2.0, RFC 7748.
    """
    p, a, b = 97, 3, 2
    disc = (-16 * (4 * (a ** 3) + 27 * (b ** 2))) % p
    assert disc != 0

    points: List[Point] = [None]
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        for y in range(p):
            if (y * y) % p == rhs:
                points.append((x, y))
    group_order = len(points)
    assert group_order == 103
    hasse_bound = 2.0 * math.sqrt(p)
    hasse_diff = abs(group_order - (p + 1))
    assert hasse_diff <= hasse_bound

    # Choose generator G = (0, 14); since #E = 103 is prime, every affine point has order 103
    G: Point = (0, 14)
    assert (G[1] ** 2 - (G[0] ** 3 + a * G[0] + b)) % p == 0
    cur = G
    ord_G = 1
    while cur is not None:
        cur = ec_add(cur, G, a, p)
        ord_G += 1
    assert ord_G == 103

    # Verify associativity on 50 deterministic triples
    rng = random.Random(25)
    for _ in range(50):
        P1, P2, P3 = rng.choice(points), rng.choice(points), rng.choice(points)
        lhs = ec_add(ec_add(P1, P2, a, p), P3, a, p)
        rhs = ec_add(P1, ec_add(P2, P3, a, p), a, p)
        assert lhs == rhs

    # First 8 multiples of G for plotting/trace
    multiples = []
    for k in range(1, 9):
        pt, _, _ = ec_mul(k, G, a, p)
        multiples.append((k, pt))

    # ECDH key exchange with Alice a_priv = 29, Bob b_priv = 43
    a_priv, b_priv = 29, 43
    A_pub, dbls_a, adds_a = ec_mul(a_priv, G, a, p)
    B_pub, dbls_b, adds_b = ec_mul(b_priv, G, a, p)
    S_alice, _, _ = ec_mul(a_priv, B_pub, a, p)
    S_bob, _, _ = ec_mul(b_priv, A_pub, a, p)
    assert S_alice == S_bob and S_alice is not None

    # Baby-Step Giant-Step (BSGS) discrete log recovery of a_priv from A_pub
    m_step = math.isqrt(ord_G) + 1
    baby: Dict[Point, int] = {}
    step_pt: Point = None
    for j in range(m_step):
        baby[step_pt] = j
        step_pt = ec_add(step_pt, G, a, p)
    # Negate m_step * G
    mG, _, _ = ec_mul(m_step, G, a, p)
    neg_mG = None if mG is None else (mG[0], (-mG[1]) % p)
    gamma = A_pub
    bsgs_giant_steps = 0
    recovered = -1
    for i in range(m_step + 1):
        bsgs_giant_steps += 1
        if gamma in baby:
            recovered = (i * m_step + baby[gamma]) % ord_G
            break
        gamma = ec_add(gamma, neg_mG, a, p)
    assert recovered == a_priv % ord_G

    return {
        "p": p,
        "a": a,
        "b": b,
        "disc_mod_p": disc,
        "group_order": group_order,
        "hasse_diff": hasse_diff,
        "hasse_bound": hasse_bound,
        "G": G,
        "ord_G": ord_G,
        "multiples_1_to_8": multiples,
        "a_priv": a_priv,
        "b_priv": b_priv,
        "A_pub": A_pub,
        "B_pub": B_pub,
        "shared_secret": S_alice,
        "a_ops": (dbls_a, adds_a),
        "bsgs_m": m_step,
        "bsgs_giant_steps": bsgs_giant_steps,
        "bsgs_total_ops": m_step + bsgs_giant_steps,
        "bsgs_recovered": recovered,
    }


# ---------------------------------------------------------------------------
# Experiment 4: GF(2)[x] Polynomial Division & CRC-32 / CRC-32C Boundaries
# ---------------------------------------------------------------------------

def crc32_bitwise(data: bytes, poly_reflected: int = 0xEDB88320, init: int = 0xFFFFFFFF, xorout: int = 0xFFFFFFFF) -> int:
    """Bit-by-bit reflected CRC-32 in GF(2)[x] (zero lookup tables)."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly_reflected
            else:
                crc >>= 1
    return (crc ^ xorout) & 0xFFFFFFFF


def crc32_raw_poly(data: bytes, poly_reflected: int = 0xEDB88320) -> int:
    """Linear CRC-32 remainder with init=0 and xorout=0 (pure GF(2)[x] linearity)."""
    return crc32_bitwise(data, poly_reflected=poly_reflected, init=0, xorout=0)


def crc32_msb_poly_remainder(msg_int: int, bit_len: int, gen_poly: int = 0x104C11DB7) -> int:
    """Direct MSB-first polynomial long division M(x)*x^32 mod G(x) over GF(2)[x]."""
    val = msg_int << 32
    for shift in range(bit_len - 1, -1, -1):
        if (val >> (shift + 32)) & 1:
            val ^= gen_poly << shift
    return val & 0xFFFFFFFF


def exp4_crc32_polynomial_boundaries() -> Dict[str, object]:
    """Verify IEEE 802.3 CRC-32 & CRC-32C test vectors, 1/2-bit & burst bounds, and linearity.

    Parameters:
      IEEE 802.3 CRC-32: G(x) = x^32+x^26+x^23+x^22+x^16+x^12+x^11+x^10+x^8+x^7+x^5+x^4+x^2+x+1
                         (normal 0x04C11DB7, reflected 0xEDB88320).
      iSCSI CRC-32C:     Castagnoli polynomial (normal 0x1EDC6F41, reflected 0x82F63B78).
    Source: RFC 3385 (2002) & IEEE 802.3 standard test vector "123456789".
    """
    tv = b"123456789"
    c_ieee = crc32_bitwise(tv, 0xEDB88320)
    c_zlib = zlib.crc32(tv) & 0xFFFFFFFF
    c_cast = crc32_bitwise(tv, 0x82F63B78)
    assert c_ieee == c_zlib == 0xCBF43926
    assert c_cast == 0xE3069283

    # Test on a 64-byte (512-bit) payload
    payload = bytes((i * 37 + 11) & 0xFF for i in range(64))
    base_crc = zlib.crc32(payload) & 0xFFFFFFFF
    n_bits = len(payload) * 8

    # 1) Exhaustive all 512 single-bit flips
    single_detected = 0
    for b in range(n_bits):
        mut = bytearray(payload)
        mut[b >> 3] ^= 1 << (b & 7)
        if (zlib.crc32(mut) & 0xFFFFFFFF) != base_crc:
            single_detected += 1
    assert single_detected == n_bits

    # 2) Exhaustive all C(512, 2) = 130,816 double-bit flips
    # Using linearity: crc(M ^ e_i ^ e_j) == crc(M) iff crc_raw(e_i) == crc_raw(e_j)
    # Verify linearity first on 100 random deltas!
    rng = random.Random(2025)
    for _ in range(100):
        delta = bytes(rng.getrandbits(8) for _ in range(64))
        xored = bytes(a ^ b for a, b in zip(payload, delta))
        lhs = zlib.crc32(xored) & 0xFFFFFFFF
        rhs = base_crc ^ crc32_raw_poly(delta)
        assert lhs == rhs

    # Now compute syndrome crc_raw(e_i) for every single bit i in 0..511
    syndromes = []
    for b in range(n_bits):
        e_vec = bytearray(64)
        e_vec[b >> 3] = 1 << (b & 7)
        syndromes.append(crc32_raw_poly(e_vec))
    double_total = n_bits * (n_bits - 1) // 2
    unique_syndromes = len(set(syndromes))
    # Two single-bit flips collide iff syndromes[i] == syndromes[j]
    double_missed = double_total - (unique_syndromes * (unique_syndromes - 1) // 2)
    double_detected = double_total - double_missed
    assert double_detected == double_total == 130816

    # 3) Burst errors of length L <= 32 (20,000 random bursts with first & last bit = 1)
    # Tested on direct MSB-first polynomial division M(x)*x^32 mod G(x)
    msg_int = int.from_bytes(payload, "big")
    base_msb = crc32_msb_poly_remainder(msg_int, n_bits)
    burst32_trials = 20000
    burst32_detected = 0
    for _ in range(burst32_trials):
        length = rng.randint(1, 32)
        if length == 1:
            pattern = 1
        elif length == 2:
            pattern = 0b11
        else:
            inner = rng.getrandbits(length - 2)
            pattern = (1 << (length - 1)) | (inner << 1) | 1
        pos = rng.randint(0, n_bits - length)
        err = pattern << pos
        if crc32_msb_poly_remainder(msg_int ^ err, n_bits) != base_msb:
            burst32_detected += 1
    assert burst32_detected == burst32_trials

    # 4) Exact 33-bit burst collision counterexample: E(x) = G(x) * x^100
    err_33 = 0x104C11DB7 << 100
    crc_after_33 = crc32_msb_poly_remainder(msg_int ^ err_33, n_bits)
    assert crc_after_33 == base_msb

    # 5) Intentional forgery via linearity: flip byte 0 by 0x5A and forge matching trailer
    m_orig = b"PAY:USER=0001;AMT=0010"
    m_fake = b"PAY:USER=0001;AMT=9999"
    delta_f = bytes(a ^ b for a, b in zip(m_orig, m_fake))
    crc_orig = zlib.crc32(m_orig) & 0xFFFFFFFF
    crc_fake_actual = zlib.crc32(m_fake) & 0xFFFFFFFF
    crc_fake_predicted = crc_orig ^ crc32_raw_poly(delta_f)
    assert crc_fake_actual == crc_fake_predicted

    return {
        "crc32_123456789": f"0x{c_ieee:08X}",
        "crc32c_123456789": f"0x{c_cast:08X}",
        "single_detected": (single_detected, n_bits),
        "double_detected": (double_detected, double_total),
        "burst32_detected": (burst32_detected, burst32_trials),
        "burst33_collision_crc": f"0x{base_msb:08X}",
        "linearity_forgery": {
            "crc_orig": f"0x{crc_orig:08X}",
            "crc_fake": f"0x{crc_fake_actual:08X}",
            "crc_delta_raw": f"0x{crc32_raw_poly(delta_f):08X}",
        },
    }


# ---------------------------------------------------------------------------
# Experiment 5: GF(2^8) Field Arithmetic (AES 0x11B) vs Reducible 0x101
# ---------------------------------------------------------------------------

AES_POLY = 0x11B  # x^8 + x^4 + x^3 + x + 1


def gf_mul(a: int, b: int, poly: int = AES_POLY) -> int:
    """Multiply two elements in GF(2)[x] / (poly) where deg(poly) = 8."""
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        carry = a & 0x80
        a = (a << 1) & 0xFF
        if carry:
            a ^= poly & 0xFF
        b >>= 1
    return res


def gf_pow(a: int, exp: int, poly: int = AES_POLY) -> int:
    """Exponentiation in GF(2^8)."""
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = gf_mul(res, base, poly)
        base = gf_mul(base, base, poly)
        exp >>= 1
    return res


def gf_inv(a: int, poly: int = AES_POLY) -> int:
    """Multiplicative inverse in GF(2^8) via Fermat's Little Theorem a^{254}."""
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(2^8)")
    return gf_pow(a, 254, poly)


def exp5_gf256_field_and_zero_divisors() -> Dict[str, object]:
    """Verify GF(2^8) under AES irreducible poly 0x11B vs reducible poly 0x101.

    Parameters:
      Irreducible: P(x) = x^8 + x^4 + x^3 + x + 1 (0x11B, FIPS 197).
      Reducible:   Q(x) = x^8 + 1 = (x + 1)^8 over GF(2) (0x101).
    """
    # Verify all 255 nonzero elements are invertible in GF(2^8) under 0x11B
    invertible_11b = 0
    zero_divisor_pairs_11b = 0
    for a in range(1, 256):
        inv = gf_inv(a, AES_POLY)
        if gf_mul(a, inv, AES_POLY) == 1:
            invertible_11b += 1
        for b in range(1, 256):
            if gf_mul(a, b, AES_POLY) == 0:
                zero_divisor_pairs_11b += 1
    assert invertible_11b == 255 and zero_divisor_pairs_11b == 0

    # Multiplicative order of 0x02 and 0x03 in GF(2^8) under 0x11B
    def mult_order(g: int) -> int:
        val = g
        k = 1
        while val != 1:
            val = gf_mul(val, g, AES_POLY)
            k += 1
        return k

    ord_02 = mult_order(0x02)
    ord_03 = mult_order(0x03)
    assert ord_02 == 51 and ord_03 == 255

    # Classic AES FIPS 197 Section 4.2.1 check: 0x57 * 0x83 = 0xC1
    aes_sample = gf_mul(0x57, 0x83, AES_POLY)
    assert aes_sample == 0xC1
    inv_53 = gf_inv(0x53, AES_POLY)
    assert inv_53 == 0xCA and gf_mul(0x53, 0xCA, AES_POLY) == 1

    # Reducible polynomial 0x101 = x^8 + 1: count invertible elements and zero divisors
    bad_poly = 0x101
    invertible_101 = 0
    zero_divisors_101 = set()
    for a in range(1, 256):
        has_inv = False
        for b in range(1, 256):
            prod = gf_mul(a, b, bad_poly)
            if prod == 1:
                has_inv = True
            if prod == 0:
                zero_divisors_101.add(a)
        if has_inv:
            invertible_101 += 1
    # Concrete zero-divisor pair under x^8 + 1: (x+1) * (x^7+...+1) = 0x03 * 0xFF = 0
    assert gf_mul(0x03, 0xFF, bad_poly) == 0

    return {
        "invertible_11b": invertible_11b,
        "zero_divisor_pairs_11b": zero_divisor_pairs_11b,
        "ord_0x02": ord_02,
        "ord_0x03": ord_03,
        "fips197_0x57_mul_0x83": f"0x{aes_sample:02X}",
        "inv_0x53": f"0x{inv_53:02X}",
        "invertible_101": invertible_101,
        "zero_divisors_101_count": len(zero_divisors_101),
    }


# ---------------------------------------------------------------------------
# Experiment 6: Reed-Solomon RS(6,3) over GF(2^8), Plank Singularity & Trade-offs
# ---------------------------------------------------------------------------

def gf_mat_inv(mat: List[List[int]]) -> Optional[List[List[int]]]:
    """Invert a k x k matrix over GF(2^8) by Gauss-Jordan elimination.

    Returns None if singular.
    """
    k = len(mat)
    aug = [row[:] + [1 if i == j else 0 for j in range(k)] for i, row in enumerate(mat)]
    for col in range(k):
        pivot = -1
        for r in range(col, k):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot == -1:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        inv_p = gf_inv(aug[col][col])
        aug[col] = [gf_mul(v, inv_p) for v in aug[col]]
        for r in range(k):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] ^ gf_mul(factor, aug[col][c]) for c in range(2 * k)]
    return [row[k:] for row in aug]


def gf_mat_mul_vec(mat: List[List[int]], vec: List[int]) -> List[int]:
    """Multiply matrix (rows x k) by vector (length k) over GF(2^8)."""
    out = []
    for row in mat:
        acc = 0
        for a, b in zip(row, vec):
            acc ^= gf_mul(a, b)
        out.append(acc)
    return out


def build_cauchy_rs_matrix(k: int, m: int) -> List[List[int]]:
    """Build systematic (k+m) x k Reed-Solomon generator matrix [I_k; C] over GF(2^8).

    Parity rows use Cauchy matrix C_{i,j} = (x_i ^ y_j)^{-1} with distinct x_i, y_j in GF(2^8).
    Every square submatrix of C is nonsingular => every k x k submatrix of [I_k; C] is invertible.
    """
    gen: List[List[int]] = []
    for i in range(k):
        gen.append([1 if i == j else 0 for j in range(k)])
    for i in range(m):
        x_i = k + i  # distinct from y_j = 0..k-1
        row = [gf_inv(x_i ^ j) for j in range(k)]
        gen.append(row)
    return gen


def build_plank1997_buggy_matrix(k: int, m: int) -> List[List[int]]:
    """Reproduce the classic Plank (1997) buggy matrix [I_k; Vandermonde(1..m)].

    Plank & Ding (2003/2005, UT-CS-03-504) proved that stacking I_k directly on top
    of a raw Vandermonde matrix V_{i,j} = (i+1)^j (over GF(2^8)) produces singular
    k x k submatrices for certain (k, m) pairs (e.g., k=4, m=3 or k=6, m=3).
    """
    gen: List[List[int]] = []
    for i in range(k):
        gen.append([1 if i == j else 0 for j in range(k)])
    for i in range(1, m + 1):
        row = [gf_pow(i, j) for j in range(k)]
        gen.append(row)
    return gen


def stripe_loss_prob(k: int, m: int, p_disk: float) -> float:
    """Exact binomial probability that > m disks fail among n = k + m independent disks."""
    n = k + m
    prob = 0.0
    for f in range(m + 1, n + 1):
        prob += math.comb(n, f) * (p_disk ** f) * ((1.0 - p_disk) ** (n - f))
    return prob


def exp6_reed_solomon_and_storage_tradeoff() -> Dict[str, object]:
    """Verify RS(6,3) exhaustive 84/84 recovery, Plank 1997 singularity & storage comparison.

    Parameters:
      k = 6 data shards, m = 3 parity shards, shard size = 20 bytes (total 120 bytes).
      Failure probability benchmark: p_disk = 0.005 (0.5% simultaneous rebuild-window failure).
    Source: Plank & Ding (UT-CS-03-504, 2005), Huang et al. (USENIX ATC 2012),
            HDFS Erasure Coding Docs, Backblaze Vaults (2015).
    """
    k, m = 6, 3
    n = k + m

    # 1) Compare Plank-1997 naive [I_k; Vandermonde] vs Cauchy [I_k; C] on RS(6,3)
    buggy_gen = build_plank1997_buggy_matrix(k, m)
    cauchy_gen = build_cauchy_rs_matrix(k, m)
    all_combos = list(itertools.combinations(range(n), k))
    assert len(all_combos) == math.comb(9, 6) == 84

    buggy_singular = []
    for keep in all_combos:
        sub = [buggy_gen[r] for r in keep]
        if gf_mat_inv(sub) is None:
            buggy_singular.append(keep)

    cauchy_singular = 0
    for keep in all_combos:
        sub = [cauchy_gen[r] for r in keep]
        if gf_mat_inv(sub) is None:
            cauchy_singular += 1
    assert cauchy_singular == 0
    assert len(buggy_singular) > 0

    # 2) Encode a 120-byte message into 9 shards of 20 bytes and recover all 84 erasure patterns
    msg = (
        b"MATH-25 Reed-Solomon RS(6,3) over GF(2^8) with AES poly 0x11B: "
        b"exact byte-level lossless reconstruction under any 3 shard loss!!"
    )[:120]
    assert len(msg) == 120
    shard_len = len(msg) // k  # 20 bytes
    data_shards = [list(msg[i * shard_len : (i + 1) * shard_len]) for i in range(k)]

    # Encode column-by-column
    encoded_shards: List[List[int]] = [[0] * shard_len for _ in range(n)]
    for pos in range(shard_len):
        col_in = [data_shards[i][pos] for i in range(k)]
        col_out = gf_mat_mul_vec(cauchy_gen, col_in)
        for r in range(n):
            encoded_shards[r][pos] = col_out[r]

    # Exhaustively test all 84 combinations of 3 erased shards (= 6 surviving shards)
    recovered_ok = 0
    for keep in all_combos:
        sub_mat = [cauchy_gen[r] for r in keep]
        inv_sub = gf_mat_inv(sub_mat)
        assert inv_sub is not None
        rec_shards = [[0] * shard_len for _ in range(k)]
        for pos in range(shard_len):
            col_surv = [encoded_shards[r][pos] for r in keep]
            col_rec = gf_mat_mul_vec(inv_sub, col_surv)
            for i in range(k):
                rec_shards[i][pos] = col_rec[i]
        rec_bytes = bytes(b for sh in rec_shards for b in sh)
        if rec_bytes == msg:
            recovered_ok += 1
    assert recovered_ok == 84

    # 3) Storage overhead, repair read amplification & stripe-loss probability comparison
    p_win = 0.005  # 0.5% failure probability per disk during a rebuild window
    schemes = [
        ("3-副本 (Replication)", 1, 2, 1),
        ("RS(4, 2)", 4, 2, 4),
        ("RS(6, 3) [HDFS 默认]", 6, 3, 6),
        ("RS(10, 4)", 10, 4, 10),
        ("LRC(12, 2, 2) [示意]", 12, 4, 6),  # 12 data + 2 local + 2 global; single repair reads 6
        ("RS(17, 3) [Backblaze Vault]", 17, 3, 17),
    ]
    scheme_rows = []
    for name, sk, sm, repair_reads in schemes:
        overhead = (sk + sm) / sk
        if "LRC" in name:
            # LRC(12, 2, 2): tolerates all 3-disk failures and 86% of 4-disk failures;
            # compute exact lower/upper bound or exact combinatorics:
            # A 4-disk failure is unrecoverable iff all 4 fall into one half-group (6 data + 1 local = 7 disks)
            # or both halves lose >=3 without enough globals? More precisely, with 2 local + 2 global:
            # Any 3 erasures recoverable; among C(16, 4) = 1820 4-erasure patterns,
            # unrecoverable iff >= 4 in one local group of 7 (2 * C(7,4) = 70 patterns) -> wait:
            # actually if 3 in group A + 1 global? Still recoverable (1 local fixes 1, 1 global fixes 1 -> no,
            # 3 in group A uses 1 local + 2 globals -> if 1 global is also lost, only 1 local + 1 global = 2 parities!).
            # Use exact standard Azure LRC(12,2,2) combinatorics: 16 shards = G1(7) + G2(7) + P_global(2).
            # A pattern of f=4 erasures (a in G1, b in G2, c in P_global, a+b+c=4) is recoverable iff
            # excess(a) + excess(b) <= 2 - c, where excess(x) = max(0, x - 1).
            unrec_4 = 0
            total_4 = math.comb(16, 4)
            for a_e in range(5):
                for b_e in range(5 - a_e):
                    c_e = 4 - a_e - b_e
                    ways = math.comb(7, a_e) * math.comb(7, b_e) * math.comb(2, c_e)
                    if max(0, a_e - 1) + max(0, b_e - 1) > 2 - c_e:
                        unrec_4 += ways
            rec_4_ratio = 1.0 - unrec_4 / total_4
            # Exact loss prob: P(f>=5) + (unrec_4/total_4)*P(f=4)
            p_loss = (unrec_4 / total_4) * math.comb(16, 4) * (p_win ** 4) * ((1 - p_win) ** 12)
            for f in range(5, 17):
                p_loss += math.comb(16, f) * (p_win ** f) * ((1 - p_win) ** (16 - f))
            extra = f"3盘全容 + {rec_4_ratio*100:.1f}% 4盘"
        else:
            p_loss = stripe_loss_prob(sk, sm, p_win)
            extra = f"任意 {sm} 盘"
        scheme_rows.append({
            "name": name,
            "k": sk,
            "m": sm,
            "overhead": overhead,
            "repair_reads": repair_reads,
            "p_loss": p_loss,
            "tolerance": extra,
        })

    return {
        "cauchy_first_parity_row": cauchy_gen[k],
        "buggy_singular_count": len(buggy_singular),
        "buggy_first_singular": buggy_singular[0],
        "cauchy_singular_count": cauchy_singular,
        "recovered_ok": recovered_ok,
        "total_erasure_combos": len(all_combos),
        "p_win": p_win,
        "scheme_rows": scheme_rows,
    }


if __name__ == "__main__":
    print("=== Experiment 1: EGCD, CRT & RSA-CRT Speedup ===")
    r1 = exp1_egcd_crt_rsa_speedup()
    g, x, y, inv = r1["egcd_65537_3120"]
    print(f"egcd(65537, 3120): gcd={g}, x={x}, y={y}, inv={inv}")
    print(f"Sunzi CRT [2 mod 3, 3 mod 5, 2 mod 7]: x = {r1['sunzi'][0]} (mod {r1['sunzi'][1]})")
    for row in r1["crt_speedup_rows"]:
        print(
            f"  RSA-{row['k']:4d} (N={row['n_bits']}b): direct_ops={row['d_ops']}, "
            f"direct={row['direct_M_bitops']:.2f}M bit-ops, crt={row['crt_M_bitops']:.2f}M bit-ops, "
            f"speedup={row['speedup']:.3f}x"
        )

    print("\n=== Experiment 2: RSA Full-Residue Proof & NIST Security Strengths ===")
    r2 = exp2_rsa_and_security_strength()
    print(
        f"p={r2['p']}, q={r2['q']}, N={r2['N']}, phi={r2['phi']}, lambda={r2['lambda']}, "
        f"e={r2['e']}, d_phi={r2['d_phi']}, d_lam={r2['d_lam']}"
    )
    print(
        f"All residues verified: {r2['all_residues_ok']}/{r2['N']} "
        f"(including {r2['non_coprime_count']} residues with gcd(m,N)>1)"
    )
    print(f"Trace m=65 -> c={r2['trace_m65']}")
    for row in r2["nist_rows"]:
        print(
            f"  Sec {row['sec_bits']:3d}-bit: RSA={row['rsa_bits']:5d}b vs ECC={row['ecc_bits']:3d}b "
            f"(ratio={row['ratio']:.2f}x)"
        )

    print("\n=== Experiment 3: Elliptic Curve E(F_97), Hasse Bound, ECDH & BSGS ===")
    r3 = exp3_elliptic_curve_ecdh()
    print(
        f"E(F_{r3['p']}): y^2 = x^3 + {r3['a']}x + {r3['b']}, disc={r3['disc_mod_p']}, "
        f"#E={r3['group_order']}, |#E-(p+1)|={r3['hasse_diff']} <= 2*sqrt(p)={r3['hasse_bound']:.2f}"
    )
    print(f"G={r3['G']}, ord(G)={r3['ord_G']}, multiples(1..8)={r3['multiples_1_to_8']}")
    print(
        f"ECDH: a={r3['a_priv']} -> A={r3['A_pub']} (dbls={r3['a_ops'][0]}, adds={r3['a_ops'][1]}), "
        f"b={r3['b_priv']} -> B={r3['B_pub']}, shared S={r3['shared_secret']}"
    )
    print(
        f"BSGS: m={r3['bsgs_m']}, giant_steps={r3['bsgs_giant_steps']}, "
        f"total_ops={r3['bsgs_total_ops']}, recovered a={r3['bsgs_recovered']}"
    )

    print("\n=== Experiment 4: GF(2)[x] & CRC-32 / CRC-32C Boundaries ===")
    r4 = exp4_crc32_polynomial_boundaries()
    print(f"Test vector '123456789': IEEE CRC-32={r4['crc32_123456789']}, iSCSI CRC-32C={r4['crc32c_123456789']}")
    print(f"Single-bit flips detected: {r4['single_detected'][0]}/{r4['single_detected'][1]}")
    print(f"Double-bit flips detected: {r4['double_detected'][0]}/{r4['double_detected'][1]}")
    print(f"Burst <=32-bit detected:   {r4['burst32_detected'][0]}/{r4['burst32_detected'][1]}")
    print(f"33-bit burst E(x)=G(x)*x^100 exact collision CRC: {r4['burst33_collision_crc']}")
    print(f"Linearity forgery check: {r4['linearity_forgery']}")

    print("\n=== Experiment 5: GF(2^8) Irreducible 0x11B vs Reducible 0x101 ===")
    r5 = exp5_gf256_field_and_zero_divisors()
    print(
        f"0x11B: invertible={r5['invertible_11b']}/255, zero_divisor_pairs={r5['zero_divisor_pairs_11b']}, "
        f"ord(0x02)={r5['ord_0x02']}, ord(0x03)={r5['ord_0x03']}"
    )
    print(f"FIPS 197 check: 0x57 * 0x83 = {r5['fips197_0x57_mul_0x83']}, inv(0x53) = {r5['inv_0x53']}")
    print(
        f"0x101 (reducible): invertible={r5['invertible_101']}/255, "
        f"zero_divisors={r5['zero_divisors_101_count']}/255"
    )

    print("\n=== Experiment 6: Reed-Solomon RS(6,3), Plank Singularity & Storage Trade-offs ===")
    r6 = exp6_reed_solomon_and_storage_tradeoff()
    print(f"Cauchy RS(6,3) first parity row (hex): {[hex(v) for v in r6['cauchy_first_parity_row']]}")
    print(
        f"Plank-1997 naive [I_6; V] singular 6x6 submatrices: {r6['buggy_singular_count']}/84 "
        f"(first singular keep-set: {r6['buggy_first_singular']})"
    )
    print(f"Cauchy [I_6; C] singular submatrices: {r6['cauchy_singular_count']}/84")
    print(f"Exhaustive RS(6,3) 3-shard loss recovery: {r6['recovered_ok']}/{r6['total_erasure_combos']} (100%)")
    print(f"Storage trade-off at rebuild-window disk failure p={r6['p_win']}:")
    for row in r6["scheme_rows"]:
        print(
            f"  {row['name']:28s} | overhead={row['overhead']:.3f}x | "
            f"repair_read={row['repair_reads']:2d}x | P(loss)={row['p_loss']:.3e} | {row['tolerance']}"
        )
