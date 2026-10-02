# Miscellaneous functions
##----------------------------------------------------------------------------------------------------------------------
export λ,
    η,
    α,
    β,
    αboundary,
    βboundary,
    r_potential,
    θ_potential,
    get_radial_roots,
    Ir,
    Gθ,
    total_mino_time


"""
Checks if a complex number is real to within √eps of its own magnitude
(or √eps absolute, whichever is larger).
"""
function _isreal2(num)
    T = typeof(real(num))
    return (abs2(imag(num)) <= eps(T) * max(abs2(num), one(T)))
end

"""
Sign of the screen coordinate β with β = 0 → +1.
β = 0 puts the observer at a θ turning point, where the β → 0± limits coincide;
`sign(0) = 0` would instead drop the observer-side θ antiderivative.
"""
@inline _signβ(β) = β < zero(β) ? -one(β) : one(β)

"""
Regularized elliptic integral of the third kind
    
# Arguments

- `n`: Parameter
- `ϕ`: Arguments
- `k`: Parameter
"""
function regularized_Pi(n, ϕ, k)
    ω = k / n
    return JacobiElliptic.F(ϕ, k) - JacobiElliptic.Pi(ω, ϕ, k)
end

function regularized_R1(α, φ, j)
    n = α^2 / (α^2 - 1)
    return 1 / (1 - α^2) * (regularized_Pi(n, φ, j))
end

function regularized_R2(α, φ, j)

    return 1 / (1 - α^2) *
           (JacobiElliptic.F(φ, j) - α^2 / (j + (1 - j) * α^2) * (JacobiElliptic.E(φ, j)
    #-α*sin(φ)*sqrt(1-j*sin(φ)^2)/(1+α*cos(φ)) #Linear Divergent term
    )) #+ 
    #inv(j+(1-j)*α^2)*(2*j-α^2/(α^2-1))*regularized_R1(α, φ, j)
end

function regularizedS1(α, φ, j)
    α2 = α * α
    return inv(1 + α2) * (JacobiElliptic.F(φ, j) + α2 * regularized_Pi(1 + α2, φ, j))# - α*f2(α, sin(φ), j)) # logarithmic divergence removed
end

function regularizedS2(α, φ, j)

    return -inv((1 + α^2) * (1 - j + α^2)) *
           ((1 - j) * JacobiElliptic.F(φ, j) + α^2 * JacobiElliptic.E(φ, j)) +# + α^2*√(1-j*sin(φ)^2)-α^3) +
           (inv(1 + α^2) + (1 - j) / (1 - j + α^2)) * regularizedS1(α, φ, j)
end

function p1(α, j)
    √abs((α^2 - 1) / (j + (1 - j) * α^2))
end

function f1(α, sinφ, j)
    p1temp = p1(α, j)
    tempsinφ = √(1 - j * sinφ^2)
    return p1temp / 2 * log(abs((p1temp * tempsinφ + sinφ) / (p1temp * tempsinφ - sinφ)))
end

function f2(α, sinφ, j)
    p2 = √((1 + α^2) / (1 - j + α^2))
    t = √(1 - j * sinφ^2)
    # (1 + p2·t)/(1 − p2·t) = (1 + p2·t)²/(1 − p2²·t²); the direct denominator
    # `1 − p2·t` cancels to exactly 0 in Float32, whereas the exact identity
    # `1 − p2²·t² = j(α²·sin²φ − cos²φ)/(1 − j + α²)` does not.
    one_minus_p2sq_tsq = j * (α^2 * sinφ^2 - (1 - sinφ^2)) / (1 - j + α^2)
    return p2 / 2 * log(abs((1 - p2) / (1 + p2) * (1 + p2 * t)^2 / one_minus_p2sq_tsq))
end

# True where the θo→0 azimuth limit beats the direct λ·Gϕ: the limit errs by O(θo), the direct
# form by O(eps/θo²) (θo = acos(·) ∈ [0,π]); the two cross at θo ≈ eps^(1/3)/20.
@inline _is_onaxis(θo::T) where {T} = min(θo, T(π) - θo) < cbrt(eps(T)) / 20

# θ_o→0 limit of the λ·Gϕ azimuth term: screen azimuth plus n·π per pole crossing.
@inline function _onaxis_λGϕ_limit(α::T, β::T, cosθo::T, n) where {T}
    s = cosθo < zero(T) ? -one(T) : one(T)
    σ = α < zero(T) ? -one(T) : one(T)
    -s * atan(β, α) - T(π) / 2 - T(n) * σ * T(π)
end

function R1(α, φ, j)
    #FIXME: This function is undefined when n=1 in Pi(n, ϕ, m) and when α^2 =1
    epsT = eps(α)
    denom = ((1 - α^2) + epsT)
    return (JacobiElliptic.Pi(-α^2 / denom + epsT, φ, j) - α * f1(α, sin(φ), j)) / denom
end

"""
φ-independent constants of the case-3 combined product `C1 = (2·r21·√AB / D)·R1(S/D, φ, j)` for one horizon
root, with `S = B·r2 + A·r1`, `D = B·r2 − A·r1`, `R = 4·A·B·r1·r2 = S² − D²` (r1, r2: the real roots measured from
the horizon root). Via R1's expansion and `n = S²/R`, `p1 = √(R/Q)`, `Q = j·D² + (1−j)·S²`, C1 = 2·r21·√AB·(S·f1 − D·Π)/R,
which is smooth at D → 0 (no Float32 cancellation in B·r2 − A·r1 near the photon sphere). R is formed directly
(not as S² − D²). Evaluate with [`_case3_R1_product`](@ref) (R > 0) or [`_case3_R1_product_R0_limit`](@ref) (R ≤ 0),
given the caller's elliptic integrals at φ.
"""
struct Case3R1Product{T}
    S::T
    D::T
    R::T
    "Π characteristic S²/R"
    n::T
    "j/n: characteristic of the regular Π(n1) in Π(n) = T − Π(n1) + F (n > 1)"
    n1::T
    "Jacobi parameter j"
    j::T
    "j·D² + (1−j)·S² = R/p1²"
    Q::T
    "√(R/Q), floored at R = 0 (read only for R > 0)"
    p1::T
    "2·r21·√AB"
    prefactor::T
end
function Case3R1Product(A::T, B::T, r1::T, r2::T, r21::T, j) where {T}
    AB = A * B
    S = B * r2 + A * r1
    D = B * r2 - A * r1
    R = 4 * AB * r1 * r2
    # The `+ eps(T)` is load-bearing: mathematically n = 1 + D²/R > 1, but in Float32 S²/R rounds to exactly 1 — the
    # Π pole — when D²/R underflows (small D, large R); +eps keeps it on the n > 1 branch, as in Float64.
    n = S * S / R + eps(T)
    Q = j * D * D + (one(T) - j) * S * S
    Case3R1Product(S, D, R, n, j / n, T(j), Q, √(max(R, zero(T)) / Q), 2 * r21 * √AB)
end

# R > 0, with tempsinφ = Δ = √(1 − j·sin²φ) and FmΠn1 = F(φ, j) − Pi(c.n1, φ, j). Since n > 1, Π = Pi(n, φ, j) =
# T − Pi(n1, φ, j) + F with T = atanh(q·tanφ/Δ)/q, q² = (n − 1)(n − j)/n. Both f1 = (p1/2)·log|(p1·Δ + s)/(p1·Δ − s)|
# and T have a log pole at cosφ = D/S (n·sin²φ = 1) that cancels in S·f1 − D·T (S·p1 = |D|/q); evaluated apart, each
# log carries an O(eps/|cosφ − D/S|) error and T reaches atanh(±1) = ±Inf. In one log, with the common factor 1 − n·s²
# divided out exactly (p1²Δ² − s² = p1²(1 − n s²), c²Δ² − q²s² = (1 − n s²)(1 − n1 s²), 1 − n1 s² = Δ² + j·u²):
#   S·f1 − D·T = (S·p1/2)·log[(p1·Δ + s)²·(Δ² + j·u²) / (p1·cosφ·Δ + u)²],   u = (D/S)·s.
# Each factor is a sum of non-negative terms except p1·cosφ·Δ + u, which vanishes only at cosφ = −D/S: the integrand's
# pole at the horizon root itself.
@inline function _case3_R1_product(c::Case3R1Product{T}, sinφ::T, cosφ::T, tempsinφ::T, FmΠn1::T) where {T}
    (; S, D, R, p1, j) = c
    u = (D / S) * sinφ
    Λ = log((p1 * tempsinφ + sinφ)^2 * muladd(j * u, u, tempsinφ * tempsinφ) / muladd(p1 * cosφ, tempsinφ, u)^2)
    return c.prefactor * ((S * p1 / 2) * Λ - D * FmΠn1) / R
end

# R ≤ 0: removable singularity (n → ∞, Π at its pole; R ∝ the radial potential at the horizon root is ≥ 0, but
# Float32 can round it to 0 or slightly below). Closed-form limit with ts = tempsinφ/sinφ and the incomplete F, E at φ:
#   C1 → 2·r21·√AB·[ts/S − (D/S²)·(cosφ·ts − (F − E))].
@inline function _case3_R1_product_R0_limit(c::Case3R1Product{T}, sinφ::T, cosφ::T, tempsinφ::T, F::T, E::T) where {T}
    (; S, D) = c
    ts = tempsinφ / sinφ
    return c.prefactor * (ts / S - (D / (S * S)) * (cosφ * ts - (F - E)))
end

@inline function _R1_alpha_combined(A::T, B::T, r1::T, r2::T, r21::T, φ, j) where {T}
    c = Case3R1Product(A, B, r1, r2, r21, j)
    sinφ = sin(φ)
    tempsinφ = √(one(T) - j * sinφ * sinφ)
    c.R ≤ zero(T) && return _case3_R1_product_R0_limit(c, sinφ, cos(φ), tempsinφ, JacobiElliptic.F(φ, j), JacobiElliptic.E(φ, j))
    return _case3_R1_product(c, sinφ, cos(φ), tempsinφ, JacobiElliptic.F(φ, j) - JacobiElliptic.Pi(c.n1, φ, j))
end

# Case-3 Jacobi modulus k3 = ((A+B)² − r21²)/(4AB). Mathematically ∈ [0, 1], but on the
# photon-sphere separatrix (case-2/3 boundary, where r3,r4 are a near-real complex pair) Float32
# rounding can push it to 1.0000001 > 1, where JacobiElliptic.K/F/E/Pi(m>1) return NaN/garbage
# (⇒ negative total_mino_time ⇒ kernel early-exit ⇒ black pixel). Clamp to the largest modulus < 1.
@inline _case3_modulus(A::T, B::T, r21::T) where {T} =
    min(((A + B)^2 - r21^2) / (4 * A * B), prevfloat(one(T)))

# Accurate Jacobi cn/sn/sc for the radial inversions (_rs_case*) and the fast-path Jacobi init near unit
# modulus. JacobiElliptic's default (Carlson) computes these via cos/sin(am); `am` switches to the A&S
# 16.15.4 small-u asymptotic when 1-m < √eps(T). In Float32 that threshold (≈3.4e-4) is reached at the
# photon ring (m≈1), where the asymptotic is invalid for the moderate argument (u~10) hit at large r →
# cn/sn off by ~0.01-0.05, which the rs = num/den inversion amplifies (den→0) into a 30-60% radius error.
# Fukushima folds correctly; the guard — Carlson's own _am branch condition — keeps the common small-m
# path, and all of Float64, on Carlson and bit-identical.
@inline _cn_acc(u::T, m::T) where {T} =
    (one(T) - m) < sqrt(eps(T)) ? JacobiElliptic.cn(JacobiElliptic.Fukushima(), u, m) : JacobiElliptic.cn(u, m)
@inline _sn_acc(u::T, m::T) where {T} =
    (one(T) - m) < sqrt(eps(T)) ? JacobiElliptic.sn(JacobiElliptic.Fukushima(), u, m) : JacobiElliptic.sn(u, m)
@inline _sc_acc(u::T, m::T) where {T} =
    (one(T) - m) < sqrt(eps(T)) ? JacobiElliptic.sc(JacobiElliptic.Fukushima(), u, m) : JacobiElliptic.sc(u, m)

"""
φ-independent constants of the case-2 horizon-pole integral `Ip = ∫dr/((r − rh)·√R)` for one horizon root `rh`
(r₊ or r₋), in a split without the `1/(rh − r3)` halves. The B-equations have `Ip = Ip_o − Ip_s` with
`Ip_s = τ/(rh − r3) − coef_h·Π(n, φ_s)`, `Ip_o = −coef_h·Π(n, φ_o)`, `coef_h = coef·r43/((rh − r3)(rh − r4))`,
`n = (rh − r3)·r41/((rh − r4)·r31)`, `coef = 2/√(r31·r42)`. Far from the hole r3 → r₊ (`r3 − r₊ ~ 1/η`): both halves are
≈ τ/(r₊ − r3) while `Ip ~ τ/r`, and Float32 loses every digit (any error in τ or φ_s is amplified by 1/(r₊ − r3)).
With `Π = F + (Π − F)` and `coef·(F(φ_o) − F(φ_s)) = τ`, the F parts and `τ/(rh − r3)` combine exactly into `τ/(rh − r4)`:

    Ip_s = τ/(rh − r4) − c·(Π − F)(n, φ_s),    Ip_o = −c·(Π − F)(n, φ_o),

with `c·(Π − F) = coef·r43·r41/((rh − r4)²·r31) · sin³φ/3 · R_J(cos²φ, Δ², 1, 1 − n·sin²φ)` for n ≤ 1 (no `1/(rh − r3)`
left) and `c = coef_h`, `Π − F = FukushimaT(t1, h1) − Π(n1, φ)`, `n1 = j/n` for n > 1 (`rh > r4`). The two halves differ
from the B-equations' by the I0 term `τ·(1/(rh − r4) − 1/(rh − r3))` (at the observer: τ = I0_inf); `Ip_o − Ip_s` is
unchanged. Evaluate with [`_case2_Pi_m_F`](@ref) given the caller's Carlson values at φ, or both horizon roots at once
with [`_case2_Pi_m_F_pair`](@ref).
"""
struct Case2PiMinusF{T}
    "multiplier of the regular part: coef·r43·r41/((rh − r4)²·r31) (n ≤ 1) or coef·r43/((rh − r3)(rh − r4)) (n > 1)"
    c::T
    "R_J characteristic: n (n ≤ 1) or j/n (n > 1)"
    n1::T
    "FukushimaT companion (1 − n)(n − j)/n (n > 1; 0 otherwise)"
    h1::T
    "n > 1: Π − F = FukushimaT(t1, h1) − Π(n1, φ)"
    transform::Bool
    "1/(rh − r4): the τ coefficient of `Ip_s`"
    inv_rh4::T
end
function Case2PiMinusF(rh3::T, rh4::T, r31::T, r41::T, r43::T, coef::T, j::T) where {T}
    n = rh3 * r41 / (rh4 * r31)
    # kept off n = j (∂_m Pi(n, φ, m) blows up there)
    if n == j
        n += eps(T)
    end
    return n > one(T) ?
        Case2PiMinusF(coef * r43 / (rh3 * rh4), j / n, (one(T) - n) * (n - j) / n, true, inv(rh4)) :
        Case2PiMinusF(coef * r43 * r41 / (rh4 * rh4 * r31), n, zero(T), false, inv(rh4))
end

# c·(Π − F)(n, φ) for cosφ ≥ 0 (case 2), from drf = R_F(cos²φ, Δ², 1), drj = R_J(cos²φ, Δ², 1, 1 − c.n1·sin²φ) and
# t1 = sinφ/(cosφ·Δ) (read only for n > 1). Odd in sinφ.
@inline _case2_Pi_m_F(c::Case2PiMinusF{T}, sinφ::T, sin2φ::T, drf::T, drj::T, t1::T) where {T} =
    c.c * (c.transform ?
        JacobiElliptic.CarlsonAlg.FukushimaT(t1, c.h1) - sinφ * muladd(c.n1 * sin2φ * T(1 / 3), drj, drf) :
        sinφ * sin2φ * T(1 / 3) * drj)

# (c·(Π − F) at r₊, at r₋) at the amplitude φ with sin²φ = sin2φ, cos²φ = cos2φ, Δ² = 1 − j·sin²φ = Δ2:
# one R_F and one two-characteristic R_J.
@inline function _case2_Pi_m_F_pair(cp::Case2PiMinusF{T}, cm::Case2PiMinusF{T}, sinφ::T, sin2φ::T, cos2φ::T, Δ2::T) where {T}
    drf, _ = JacobiElliptic.CarlsonAlg.DRF(cos2φ, Δ2, one(T))
    (drj_p, _), (drj_m, _) =
        JacobiElliptic.CarlsonAlg.DRJ(cos2φ, Δ2, one(T), (one(T) - cp.n1 * sin2φ, one(T) - cm.n1 * sin2φ))
    t1 = sinφ / (√cos2φ * √Δ2 + eps(T))
    return _case2_Pi_m_F(cp, sinφ, sin2φ, drf, drj_p, t1), _case2_Pi_m_F(cm, sinφ, sin2φ, drf, drj_m, t1)
end

# Case-2 `Case2PiMinusF` constants at r₊ and r₋ from the (real) roots.
@inline function _case2_Pi_m_F_constants(metric::Kerr{T}, roots::NTuple{4}) where {T}
    _, _, r3, r4 = roots
    _, r31, r32, r41, r42, r43 = _get_root_diffs(roots...)
    a = metric.spin
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)
    coef = 2 / √(r31 * r42)
    k = r32 * r41 / (r31 * r42)
    return Case2PiMinusF(rp - r3, rp - r4, r31, r41, r43, coef, k), Case2PiMinusF(rm - r3, rm - r4, r31, r41, r43, coef, k)
end

# Observer-end (Ip_o, Im_o) of the case-2 split (`Case2PiMinusF`): φ_o has sin²φ_o = r31/r41, cos²φ_o = r43/r41,
# Δ²_o = r43/r42 (no cancellation).
@inline function _case2_Ipm_observer(cp::Case2PiMinusF{T}, cm::Case2PiMinusF{T}, r31::T, r41::T, r42::T, r43::T) where {T}
    s2o = r31 / r41
    Gp, Gm = _case2_Pi_m_F_pair(cp, cm, √s2o, s2o, r43 / r41, r43 / r42)
    return -Gp, -Gm
end
@inline function _case2_Ipm_observer(metric::Kerr, roots::NTuple{4})
    _, r31, _, r41, r42, r43 = _get_root_diffs(roots...)
    return _case2_Ipm_observer(_case2_Pi_m_F_constants(metric, roots)..., r31, r41, r42, r43)
end

# Emission-end (Ip_s, Im_s) of the case-2 split at radius rs ≥ r4 and Mino time τ, signs as in
# `radial_w_I0_terms_integrals_case2` (νr: before the radial turning point). sin²φ_s = (rs − r4)·r31/((rs − r3)·r41),
# cos²φ_s = r43·(rs − r1)/((rs − r3)·r41), Δ²_s = r43·(rs − r2)/((rs − r3)·r42) (no cancellation).
@inline function _case2_Ipm_w_I0_terms(metric::Kerr{T}, rs, roots::NTuple{4}, τ, νr) where {T}
    r1, r2, r3, r4 = roots
    _, r31, _, r41, r42, r43 = _get_root_diffs(roots...)
    cp, cm = _case2_Pi_m_F_constants(metric, roots)
    s2 = abs((rs - r4) / (rs - r3) * r31 / r41)
    r43_rs3 = r43 / (rs - r3)
    Gp, Gm = _case2_Pi_m_F_pair(cp, cm, √s2, s2, r43_rs3 * (rs - r1) / r41, r43_rs3 * (rs - r2) / r42)
    return τ * cp.inv_rh4 + (νr ? -Gp : Gp), τ * cm.inv_rh4 + (νr ? -Gm : Gm)
end

function R2(α, φ, j)
    #FIXME: This function is undefined when α*cos(φ) = 1
    epsT = eps(α)
    denom = ((1 - α^2) + epsT)
    return (
        JacobiElliptic.F(φ, j) -
        α^2 / (j + (1 - j) * α^2) * (
            JacobiElliptic.E(φ, j) -
            α * sin(φ) * √(1 - j * sin(φ)^2) / ((1 + α * cos(φ)) + epsT)
        )
    )/denom + inv(j + (1 - j) * α^2) * (2 * j + α^2 / ((1 - α^2) + epsT)) * R1(α, φ, j)
end

function S1(α, φ, j)
    α2 = α * α
    return inv(1 + α2) * (
        JacobiElliptic.F(φ, j) + α2 * JacobiElliptic.Pi(1 + α2, φ, j) -
        α * f2(α, sin(φ), j)
    )
end

function S2(α, φ, j)
    return -inv((1 + α^2) * (1 - j + α^2)) * (
        (1 - j) * JacobiElliptic.F(φ, j) +
        α^2 * JacobiElliptic.E(φ, j) +
        α^2 * √(1 - j * sin(φ)^2) * (α - tan(φ)) / (1 + α * tan(φ)) - α^3
    ) + (inv(1 + α^2) + (1 - j) / (1 - j + α^2)) * S1(α, φ, j)
end

"""
Energy reduced azimuthal angular momentum

# Arguments

- `metric`: Kerr
- `α`: Horizontal Bardeen screen coordinate
- `θo`: Observer inclination
"""
function λ(::Kerr, α, θo)
    return -α * sin(θo)
end

"""
Energy reduced Carter integral

# Arguments

- `metric`: Kerr
- `α`: Horizontal Bardeen screen coordinate
- `β`: Bardeen vertical coordinate
- `θo`: Observer inclination
"""
function η(metric::Kerr, α, β, θo)
    return (α^2 - metric.spin^2) * cos(θo)^2 + β^2
end

"""
Horizontal Bardeen Screen Coordinate

# Arguments

- `metric`: Kerr
- `α`: Horizontal Bardeen screen coordinate
- `θo`: Observer inclination
"""
function α(::Kerr, λ, θo)
    return -λ / sin(θo)
end

"""
Vertical Bardeen Screen Coordinate

# Arguments

- `metric`: Kerr
- `λ`: Energy-reduced azimuthal angular momentum
- `η`: Energy reduced Carter integral 
- `θo`: Observer inclination
"""
function β(metric::Kerr, λ, η, θo)
    temp = η - (α(metric, λ, θo)^2 - metric.spin^2) * cos(θo)^2
    return sqrt(max(temp, zero(temp)))
end

"""
Defines a horizontal boundary on the assymptotic observer's screen that emission that from θs must fall within.

# Arguments

- `metric`: Kerr metric
- `θs`  : Emission Inclination
"""
@inline function αboundary(metric::Kerr, θs)
    return metric.spin * sin(θs)
end

"""
Defines a vertical boundary on the assymptotic observer's screen that emission that from θs must fall within.

# Arguments

- `metric`: Kerr{T} metric
- `α`   : Horizontal Bardeen screen coordinate
- `θo`  : Observer inclination
- `θs`  : Emission Inclination
"""
@inline function βboundary(metric::Kerr, α, θo, θs)
    a = metric.spin
    cosθs2 = cos(θs)^2
    temp = (cos(θo)^2 - cosθs2) * (α^2 - a^2 * (1 - cosθs2)) / (cosθs2 - 1)
    return √max(temp, zero(temp)) #eq 15 DOI 10.3847/1538-4357/acafe3 
end

"""
Radial potential of spacetime

# Arguments

- `metric`: Kerr{T} metric
- `η`  : Reduced Carter constant
- `λ`  : Reduced azimuthal angular momentum
- `r`  : Boyer Lindquist radius
"""
function r_potential(metric::Kerr, η, λ, r)
    a = metric.spin
    λ2 = λ^2
    return a * (a * (r * (r + 2) - η) - 4 * λ * r) +
           r * ((η + η) + (λ2 + λ2) + r * (-η - λ2 + r^2)) # Eq 7 PhysRevD.101.044032
end

"""
Theta potential of a Kerr black hole

# Arguments

- `metric`: Kerr{T} metric
- `η`  : Reduced Carter constant
- `λ`  : Reduced azimuthal angular momentum
- `θ`  : Boyer Lindquist inclination
"""
function θ_potential(metric::Kerr, η, λ, θ)
    a = metric.spin
    # cot²θ = ∞ at the poles, reached only by λ=0 geodesics where λ²cot²θ vanishes;
    # keep the 0·∞ at 0 rather than NaN.
    cot2 = iszero(sin(θ)) ? zero(θ) : cot(θ)^2
    return η + a^2 * cos(θ)^2 - λ^2 * cot2
end

##----------------------------------------------------------------------------------------------------------------------
# Radial functions
##----------------------------------------------------------------------------------------------------------------------
# Throw-free complex helpers: Base `sqrt(::Complex)` rescales via `exponent`, which throws inside GPU kernels.
@inline _complex_inv(z) = conj(z) / abs2(z)
@inline _complex_cbrt(z) = abs(z)^(one(real(z)) / 3) * cis(angle(z) / 3)
@inline function _complex_sqrt(z)
    x, y = reim(z)
    (x == 0) & (y == 0) && return complex(zero(x), y)
    ξ = sqrt((hypot(x, y) + abs(x)) / 2)
    η = y / (2ξ)
    x >= 0 ? complex(ξ, η) : complex(abs(η), copysign(ξ, y))
end
@inline _argmax_real(x1, x2, x3) = real(x1) >= real(x2) ? (real(x1) >= real(x3) ? x1 : x3) : (real(x2) >= real(x3) ? x2 : x3)

# Largest root ξ₀ ≥ 0 of the Ferrari resolvent f(ξ) = 8ξ³ + 8Aξ² + Dξ − B², D = 2A² − 8C (f(0) = −B²), given the
# cubic-formula value ξc. Near a double root at ξ = 0 (R(r) ≈ (r² + A/2)², the principal null direction) the cubic
# formula resolves ξ₀ only to ~√eps·A and B/√ξ₀ becomes 0/0. There the small-ξ quadratic 8Aξ² + Dξ − B² = 0 is well
# conditioned; two Newton steps on the full cubic polish it. The switch at eps^(1/6)·A is where the cubic formula's
# error (with B, D from the screen point) exceeds the polished root's.
@inline function _resolvent_root(A::T, B::T, D::T, ξc::Complex{T}) where {T}
    (A > zero(T) && real(ξc) < eps(T)^(one(T) / 6) * A) || return ξc
    s = √(D^2 + 32A * B^2)
    ξ = D > zero(T) ? 2B^2 / (D + s) : (s - D) / (16A)
    for _ in 1:2
        fp = (24ξ + 16A) * ξ + D
        ξ = iszero(fp) ? ξ : ξ - (((8ξ + 8A) * ξ + D) * ξ - B^2) / fp
    end
    complex(ξ)
end

# Coefficients of R(r) = r⁴ + A r² + B r + C, and D = 2A² − 8C (linear coefficient of the Ferrari resolvent).
@inline function _radial_coeffs(metric::Kerr, η, λ)
    a = metric.spin
    A = a^2 - η - λ * λ
    C = -a^2 * η
    promote(A, 2 * (η + (λ - a)^2), C, 2A^2 - 8C)
end
# Screen-point quantities shared by the radial and the θ side: u = α + a·sinθo (the α-offset from the principal null
# direction (−a sinθo, 0)), w = a²sin²θo − α² − β² in the product form u(2a sinθo − u) − β² (the cancellation carried
# exactly by u), and v = 2a·sinθo·β. Both sides degenerate where w² + v² = 0, i.e. at the principal null direction.
@inline function _screen_wv(a, α, β, θo)
    s, c = sincos(θo)
    u = α + a * s
    (; s, c, u, w = u * (2a * s - u) - β^2, v = 2a * s * β)
end

# From the screen point: B = 2(β² + u²) and D = 2(w² + v²) are sums of squares that vanish at the principal null
# direction, so they keep full relative precision near it (formed from η, λ they lose it to cancellation).
@inline function _radial_coeffs(metric::Kerr, α, β, θo)
    a = metric.spin
    (; c, u, w, v) = _screen_wv(a, α, β, θo)
    promote(2 * (a * c)^2 + w, 2 * (u^2 + β^2), -a^2 * ((α - a) * (α + a) * c^2 + β^2), 2 * (w^2 + v^2))
end

"""
Returns roots of \$r^4 + (a^2-η-λ^2)r^2 + 2(η+(a-λ)^2)r - a^2η\$.
With two real roots they come first: `(r1, r2)` real, `(r3, r4)` a conjugate pair.

# Arguments

- `metric`: Kerr{T} metric
- `η`  : Reduced Carter constant
- `λ`  : Reduced azimuthal angular momentum
"""
get_radial_roots(metric::Kerr, η, λ) = _radial_roots(_radial_coeffs(metric, η, λ)...)

"""
Radial roots of the ray through the screen point `(α, β)` of an observer at inclination `θo`; same as
`get_radial_roots(metric, η(metric, α, β, θo), λ(metric, α, θo))`, but accurate near the principal null direction
`(α, β) = (−a sinθo, 0)`.
"""
get_radial_roots(metric::Kerr, α, β, θo) = _radial_roots(_radial_coeffs(metric, α, β, θo)...)

# Far from the hole (b = √η ≫ 1) A ≈ −b², C ≈ −a²b², B ≈ 2b², D ≈ 2b⁴, and the resolvent terms P³, Q² ~ A⁶/432
# overflow Float32 at b ≈ 2700 (Inf − Inf = NaN roots). Above `_roots_scale_limit(T)` (|A| ≈ b² ≳ 2¹⁹ in Float32,
# never reached in Float64) the quartic is solved for x = r/σ, σ a power of two (exact rescaling of coefficients and
# roots, throw-free: no `exponent`); below it the roots are bit-identical to the unscaled formula.
@inline _roots_scale_limit(::Type{T}) where {T} = ldexp(one(T), exponent(floatmax(T)) ÷ 6 - 2)
function _radial_roots(A::T, B::T, C::T, D::T) where {T}
    L = _roots_scale_limit(T)
    # σ = 1 below the limit: x/1 and 1·x are exact, so one call site serves both regimes
    σ = if abs(A) > L || abs(C) > L^2 || abs(B) > L * √L
        m = max(abs(A), √abs(C), abs(B)^(T(2) / 3))       # (no `cbrt`: Base.cbrt(::Float32) computes in Float64)
        ldexp(one(T), unsafe_trunc(Int, log2(m)) ÷ 2)
    else
        one(T)
    end
    σ2 = σ * σ
    roots = σ .* _radial_roots_unscaled(A / σ2, B / (σ2 * σ), C / (σ2 * σ2), D / (σ2 * σ2))
    _vieta_inner_roots(roots, B, C)
end

# Far from the hole the quartic has a real outer pair r₁ ≈ −b, r₄ ≈ b (b² ≈ η + λ²) and an inner pair r₂, r₃ → r₋, r₊
# with |r₂|, |r₃| ≪ b. Ferrari forms the inner pair as differences of O(b) terms after a resolvent whose two largest
# roots are nearly equal: their absolute error grows ~eps·b² (Float32: 1e-3 at b = 1500, the pair misclassified as
# complex beyond b ≈ 7500; Float64: 2e-8 at b = 1.5e5). The outer pair stays accurate to a few eps relative, and Vieta
# gives the inner pair from it without cancellation: r₂r₃ = C/(r₁r₄), r₂ + r₃ = −(B + r₂r₃·(r₁ + r₄))/(r₁r₄)
# (from Σrᵢrⱼrₖ = −B; the cancellation in r₁ + r₄ costs eps·b·|r₂r₃|, negligible next to |B| ~ 2b²).
# Used when the outer pair dominates the inner one by 16×, where the Vieta pair is accurate to O(eps) relative.
@inline function _vieta_inner_roots(roots::NTuple{4,Complex{T}}, B::T, C::T) where {T}
    r1, r2, r3, r4 = roots
    # outer pair: smallest and largest real part
    lo = _argmin_real(r1, r2, r3, r4)
    hi = _argmax_real(_argmax_real(r1, r2, r3), r4, r4)
    rlo, rhi = real(lo), real(hi)
    (_isreal2(lo) && _isreal2(hi) && rlo < zero(T) < rhi) || return roots
    P = rlo * rhi
    q = C / P
    h = -(B + q * (rlo + rhi)) / (2P)        # (r₂ + r₃)/2
    disc = h * h - q
    (abs(h) + √abs(disc)) * 16 < min(-rlo, rhi) || return roots
    if disc ≥ zero(T)
        x1 = h + copysign(√disc, h)          # larger-magnitude inner root
        x2 = iszero(x1) ? zero(T) : q / x1
        x_lo, x_hi = minmax(x1, x2)
        (complex(rlo), complex(x_lo), complex(x_hi), complex(rhi))
    else
        w = √(-disc)
        (complex(rlo), complex(rhi), complex(h, w), complex(h, -w))
    end
end
@inline _argmin_real(x1, x2, x3, x4) = let a = real(x1) <= real(x2) ? x1 : x2, b = real(x3) <= real(x4) ? x3 : x4
    real(a) <= real(b) ? a : b
end

function _radial_roots_unscaled(A::T, B::T, C::T, D::T) where {T}
    A2 = A + A

    P = -A^2 / T(12) - C
    Q = -A / T(3) * (A * A / T(36) + zero(T)im - C) - B^2 / T(8)

    negΔ3 = T(4) * P * P * P + T(27) * (Q^2)
    # Cardano branch aligned with −Q (the other sign cancels, down to ωp = 0 and 0/0 below)
    sq = _complex_sqrt(negΔ3 / T(108) + zero(T)im)
    ωp = _complex_cbrt(-Q / T(2) + (real(conj(Q) * sq) > zero(T) ? -sq : sq))

    Cs = (-T(1 / 2) + (√T(3) / 2)im, -T(1 / 2) - (√T(3) / 2)im, one(T) + zero(T)im) .* ωp

    v = -P .* _complex_inv.(T(3) .* Cs)

    ξ0 = _resolvent_root(A, B, D, _argmax_real((Cs .+ v)...) - A / T(3))
    ξ02 = 2ξ0

    predet1 = A2 + ξ02
    predet2 = iszero(B) ? zero(ξ0) : (√T(2) * B) * _complex_inv(_complex_sqrt(ξ0))
    det1 = _complex_sqrt(-(predet1 - predet2))
    det2 = _complex_sqrt(-(predet1 + predet2))

    sqrtξ02 = _complex_sqrt(ξ02)

    r1 = (-sqrtξ02 - det1) / 2
    r2 = (-sqrtξ02 + det1) / 2
    r3 = (sqrtξ02 - det2) / 2
    r4 = (sqrtξ02 + det2) / 2

    # All case-3 formulas assume that the two real roots precede the complex
    # conjugate pair.  Near a branch boundary the quartic formula can instead
    # return them in slots 1 and 4, which makes products such as
    # (r3 - r2) * (r4 - r2) spuriously negative after taking `real`.
    roots = (r1, r2, r3, r4)
    if _isreal2(r1) && _isreal2(r4) && !_isreal2(r2) && !_isreal2(r3)
        # Keep the conventional orientation of the conjugate pair as well:
        # positive imaginary part in slot 3 and negative in slot 4.
        roots = (r1, r4, r2, r3)
    end
    return roots
end

@inline function _get_root_diffs(r1, r2, r3, r4)
    return r2 - r1, r3 - r1, r3 - r2, r4 - r1, r4 - r2, r4 - r3
end

"""
Mino time of trajectory between an observer at infinity and point at radius rs

# Arguments 

- `pix` : Pixel information
- `rs` : Emission radius
- `νr` : Sign of the radial velocity at emission.
"""
function mino_time(pix, rs, νr)
    return Ir(pix, νr, rs)[1]
end

"""
Returns the antiderivative \$I_r=\\int\\frac{dr}{\\sqrt{\\mathcal{R(r)}}}\$ evaluated at infinity.
See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `roots`  : Roots of the radial potential
"""
function Ir_inf(metric::Kerr{T}, roots) where {T}
    #root_diffs = _get_root_diffs(roots...)
    numreals = sum(map(_isreal2, roots))

    if numreals == 4 #case 2
        return Ir_inf_case1_and_2(metric, map(real, roots))
    elseif numreals == 2 #case3
        return Ir_inf_case3(metric, roots)
    else #case 4
        return Ir_inf_case4(metric, roots)
    end
end

function Ir_inf_case1_and_2(::Kerr, roots::NTuple{4})
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)

    k = r32 * r41 / (r31 * r42)
    coef = 2 / √real(r31 * r42)
    Ir_inf = coef * JacobiElliptic.F(asin(√(r31 / r41)), k)

    return Ir_inf
end

function Ir_inf_case3(::Kerr, roots::NTuple{4})
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)

    r1, r2, r21 = real.((r1, r2, r21))

    A2 = abs2(r32)
    B2 = abs2(r31)
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)
    coef = 1 * √inv(A * B)
    return coef * JacobiElliptic.F((acos(clamp((A - B) / (A + B), -1, 1))), k3)

end

function Ir_inf_case4(::Kerr{T}, roots::NTuple{4}) where {T}
    _, r2, _, r4 = roots

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2


    k4 = T(4) * C * D / (C + D)^2

    go = √max((T(4)a2^2 - (C - D)^2) / ((C + D)^2 - T(4)a2^2), zero(T))

    return 2 / (C + D) * JacobiElliptic.F(T(π / 2) + atan(go), k4)
end

"""
Returns the antiderivative \$I_r=\\int\\frac{dr}{\\sqrt{\\mathcal{R(r)}}}\$.
See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `rs` : Emission radius
- `roots`  : Roots of the radial potential
- `νr` : Radial emission direction (Only necessary for case 1&2 geodesics)
"""
function Ir_s(metric::Kerr{T}, rs, roots, νr) where {T}
    numreals = sum(_isreal2.(roots))

    if numreals == 4 #case 2
        return Ir_s_case1_and_2(metric, rs, real.(roots), νr)
    elseif numreals == 2 #case3
        return Ir_s_case3(metric, rs, roots)
    else #case 4
        return Ir_s_case4(metric, rs, roots)
    end
end

function Ir_s_case1_and_2(::Kerr{T}, rs, roots::NTuple{4}, νr) where {T}
    _, _, r3, r4 = roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)

    k = r32 * r41 / (r31 * r42)
    x2_s = √abs((rs - r4) / (rs - r3) * r31 / r41)
    coef = 2 / √real(r31 * r42)
    Ir_s = (x2_s > 1) ? T(Inf) : coef * JacobiElliptic.F(asin(x2_s), k)

    return -(-1)^νr * Ir_s
end

function Ir_s_case3(::Kerr, rs, roots::NTuple{4})
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)

    r1, r2, r21 = real.((r1, r2, r21))

    A2 = abs2(r32)
    B2 = abs2(r31)
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)
    temprat = B * (rs - r2) / (A * (rs - r1))
    x3_s = clamp(((1 - temprat) / (1 + temprat)), -1, 1)
    coef = 1 * √inv(A * B)
    Ir_s = coef * JacobiElliptic.F((acos(x3_s)), k3)

    return Ir_s
end

function Ir_s_case4(::Kerr{T}, rs, roots::NTuple{4}) where {T}
    _, r2, _, r4 = roots

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2


    k4 = T(4) * C * D / (C + D)^2

    go = √max((T(4)a2^2 - (C - D)^2) / ((C + D)^2 - T(4)a2^2), zero(T))
    x4_s = (rs + b1) / a2
    coef = 2 / (C + D)
    Ir_s = coef * JacobiElliptic.F(atan(x4_s) + atan(go), k4)
    return Ir_s
end

"""
Returns the antiderivative \$I_ϕ=\\int\\frac{a(2Mr-a\\lambda)}{\\sqrt{\\Delta\\mathcal{R(r)}}}dr\$ evaluated at infinity
without I0 terms.

See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `roots` : Radial roots
- `λ`  : Reduced azimuthal angular momentum
"""
function Iϕ_inf(metric::Kerr{T}, roots, λ) where {T}
    numreals = sum(_isreal2.(roots))

    if numreals == 4 #case 2
        return Iϕ_inf_case2(metric, real.(roots), λ)
    elseif numreals == 2 #case3
        return Iϕ_inf_case3(metric, roots, λ)
    else #case4
        return Iϕ_inf_case4(metric, roots, λ)
    end
end

function Iϕ_inf_case2(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)
    # Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `Iϕ_w_I0_terms_case2`)
    Ipo_inf_m_I0_terms, Imo_inf_m_I0_terms = _case2_Ipm_observer(metric, roots)

    return 2a / (rp - rm) *
           ((rp - a * λ / 2) * Ipo_inf_m_I0_terms - (rm - a * λ / 2) * Imo_inf_m_I0_terms)
end

function Iϕ_inf_case3(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r1, r2, r21 = real.((r1, r2, r21))

    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)
    rp1 = real(rp - r1)
    rp2 = real(rp - r2)
    rm1 = real(rm - r1)
    rm2 = real(rm - r2)

    A2 = abs2(r32)
    B2 = abs2(r31)
    if A2 < zero(T) || B2 < zero(T)
        return T(Inf)
    end
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)

    x3_o = clamp((A - B) / (A + B), -1, 1)
    φ_o = acos(x3_o)

    (isnan(φ_o)) && return T(NaN)

    C1p_o = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_o, k3)
    C1m_o = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_o, k3)

    Ip = -inv(B * rp2 + A * rp1) * C1p_o
    Im = -inv(B * rm2 + A * rm1) * C1m_o

    return (2a / (rp - rm) * ((rp - a * λ / 2) * Ip - (rm - a * λ / 2) * Im))
end

function Iϕ_inf_case4(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    _, r2, _, r4 = roots
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2

    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    (isnan(x4_p) || isnan(x4_m)) && return T(NaN)
    S1p_o = S1(gp, T(π / 2) + atan(go), k4)
    S1m_o = S1(gm, T(π / 2) + atan(go), k4)

    Ip =
        go / (a2 * (1 - go * x4_p)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * (S1p_o))
    Im =
        go / (a2 * (1 - go * x4_m)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * (S1m_o))

    return 2a / (rp - rm) * ((rp - a * λ / 2) * Ip - (rm - a * λ / 2) * Im)
end

"""
Returns the antiderivative \$I_ϕ=\\int\\frac{a(2Mr-a\\lambda)}{\\sqrt{\\Delta\\mathcal{R(r)}}}dr\$ with full I0 terms.

See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `τ`: Minotime 
- `roots` : Radial roots
- `νr` : Radial emission direction (Only necessary for case 1&2 geodesics)
- `λ`  : Reduced azimuthal angular momentum
"""
function Iϕ_w_I0_terms(metric::Kerr{T}, rs, τ, roots, νr, λ) where {T}
    numreals = sum(_isreal2.(roots))

    if numreals == 4 #case 2
        return Iϕ_w_I0_terms_case2(metric, rs, τ, real.(roots), νr, λ)
    elseif numreals == 2 #case3
        return Iϕ_w_I0_terms_case3(metric, rs, τ, roots, λ)
    else #case4
        return Iϕ_w_I0_terms_case4(metric, rs, τ, roots, λ)
    end
end

function Iϕ_w_I0_terms_case2(metric::Kerr{T}, rs, τ, roots::NTuple{4}, νr, λ) where {T}
    _, _, r3, r4 = roots
    _, r31, _, r41, _, _ = _get_root_diffs(roots...)
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)

    x2_s = √max((rs - r4) / (rs - r3) * r31 / r41, zero(T))
    #!(-1 < x2_s < 1) 
    !(x2_s < 1) && return T(Inf)

    # Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `Iϕ_inf_case2`)
    Ip_s, Im_s = _case2_Ipm_w_I0_terms(metric, rs, roots, τ, νr)

    return 2a / (rp - rm) * ((rp - a * λ / 2) * Ip_s - (rm - a * λ / 2) * Im_s)
end

function Iϕ_w_I0_terms_case3(metric::Kerr{T}, rs, τ, roots::NTuple{4}, λ) where {T}
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r1, r2, r21 = real.((r1, r2, r21))

    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)
    rp1 = real(rp - r1)
    rp2 = real(rp - r2)
    rm1 = real(rm - r1)
    rm2 = real(rm - r2)

    A2 = abs2(r32)
    B2 = abs2(r31)
    if A2 < zero(T) || B2 < zero(T)
        return T(Inf)
    end
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)

    temprat = B * (rs - r2) * real(inv(A * (rs - r1)))
    x3_s = clamp(((1 - temprat) * real(inv(1 + temprat))), -1, 1)
    φ_s = acos(x3_s)

    (isnan(φ_s)) && return T(NaN)

    C1p_s = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_s, k3)
    C1m_s = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_s, k3)

    Ip = -inv(B * rp2 + A * rp1) * ((B + A) * τ - C1p_s)
    Im = -inv(B * rm2 + A * rm1) * ((B + A) * τ - C1m_s)

    return -(2a / (rp - rm) * ((rp - a * λ / 2) * Ip - (rm - a * λ / 2) * Im))
end

function Iϕ_w_I0_terms_case4(metric::Kerr{T}, rs, τ, roots::NTuple{4}, λ) where {T}
    _, r2, _, r4 = roots
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    x4_s = (rs + b1) / a2
    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2

    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    (isnan(x4_s) || isnan(x4_p) || isnan(x4_m)) && return T(Inf)
    S1p_s = S1(gp, atan(x4_s) + atan(go), k4)
    S1m_s = S1(gm, atan(x4_s) + atan(go), k4)

    Ip =
        go / (a2 * (1 - go * x4_p)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * (-S1p_s))
    Im =
        go / (a2 * (1 - go * x4_m)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * (-S1m_s))

    return -2a / (rp - rm) * ((rp - a * λ / 2) * Ip - (rm - a * λ / 2) * Im)
end

"""
Returns the antiderivative \$I_t=\\int\\frac{r^2\\Delta+2Mr(r^2+a^2-a\\lambda)}{\\sqrt{\\Delta\\mathcal{R(r)}}}dr\$ 
evaluated at infinity without I0 terms.

See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `roots` : Radial roots
- `λ`  : Reduced azimuthal angular momentum
"""
function It_inf(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    numreals = sum(_isreal2.(roots))

    if numreals == 4 #case 2
        return It_inf_case2(metric, real.(roots), λ)
    elseif numreals == 2 #case3
        return It_inf_case3(metric, roots, λ)
    else #case4
        return It_inf_case4(metric, roots, λ)
    end
end

function It_inf_case2(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    _, _, r3, r4 = roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r43 = r4 - r3
    a = metric.spin
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)

    k = r32 * r41 / (r31 * r42)
    x2_o = √abs(r31 / r41)

    coef = 2 / √(r31 * r42)
    n = abs(r41 / r31)
    E_o = √(r31 * r42) * JacobiElliptic.E(asin(x2_o), k)

    #equation B37
    I1_total =
        log(16 / (r31 + r42)^2) / 2 + r43 * (coef * regularized_Pi(n, asin(inv(√n)), k))# Removed the logarithmic divergence
    #equation B38
    I2_total = r3 - E_o # asymptotic Divergent piece is not included

    # Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `It_w_I0_terms_case2`)
    Ip_total, Im_total = _case2_Ipm_observer(metric, roots)

    return -(
        4 / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        2 * I1_total +
        I2_total
    )
end

function It_inf_case3(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r21 = real(r21)
    r2 = real(r2)
    r1 = real(r1)
    a = metric.spin
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)
    rp1 = real(rp - r1)
    rp2 = real(rp - r2)
    rm1 = real(rm - r1)
    rm2 = real(rm - r2)

    A2 = abs2(r32)
    B2 = abs2(r31)
    if A2 < zero(T) || B2 < zero(T)
        return T(Inf)
    end
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)   # A, B, r21 are real here

    x3_o = min((A - B) / (A + B), 1)
    φ_o = acos(x3_o)

    (isnan(φ_o)) && return T(NaN)

    αo = (B + A) / (B - A)

    Π1_o = 2 * r21 * √real(A * B) / (B2 - A2) * regularized_R1(αo, φ_o, k3) # Divergence is removed, will be added back in the end
    Π2_o = ((2 * r21 * √(A * B) / (B2 - A2))^2) * regularized_R2(αo, φ_o, k3)# Divergence is removed, will be added back in the end

    C1p_o = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_o, k3)
    C1m_o = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_o, k3)

    # Removed logarithmic divergence
    I1_total = Π1_o + log(16 * r21^2 / ((A2 - B2)^2 + 4 * A * B * r21^2)) / 2
    # Removed linear divergence
    I2_total = (-√(A * B) * (Π2_o)) + (B * r2 + A * r1) / (A + B)
    Ip_total = -inv(B * rp2 + A * rp1) * C1p_o
    Im_total = -inv(B * rm2 + A * rm1) * C1m_o

    return -(
        4 / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        2 * I1_total +
        I2_total
    )
end

function It_inf_case4(metric::Kerr{T}, roots::NTuple{4}, λ) where {T}
    oneT = one(T)
    a = metric.spin
    _, r2, _, r4 = roots

    rp = one(T) + √(oneT - a^2)
    rm = one(T) - √(oneT - a^2)

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2

    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    (isnan(x4_p) || isnan(x4_m)) && return T(NaN)
    S1p_o = S1(gp, T(π / 2) + atan(go), k4)
    S1m_o = S1(gm, T(π / 2) + atan(go), k4)

    Π1_o = 2 / (C + D) * (a2 / go * (1 + go^2)) * regularizedS1(go, T(π / 2) + atan(go), k4) # Divergence is removed, will be added back in the end
    Π2_o =
        2 / (C + D) * (a2 / go * (1 + go^2))^2 * regularizedS2(go, T(π / 2) + atan(go), k4) # Divergence is removed, will be added back in the end

    I1_total =
        -(Π1_o) +
        log(
            (
                T(16) *
                (oneT + go^2 - sqrt((oneT + go^2) * (oneT + go^2 - k4))) *
                (oneT + go^2 - k4)
            ) / (
                (C + D)^2 *
                ((oneT + go^2)^2 - k4) *
                k4 *
                (oneT + sqrt(oneT - k4 / (oneT + go^2)))
            ),
        ) / T(2)

    # Removed linear divergence
    I2_total =
        -2(a2 / go - b1) * (Π1_o) + (Π2_o) - (
            (
                16 * a2^4 + (C^2 - D^2)^2 - 8 * (a2^2) * (C^2 + D^2) +
                8 * (a2^3) * (C + D - 2 * b1 * go) +
                2 * a2 * (C + D) * (-(C - D)^2 + 2 * b1 * (C + D) * go)
            ) / (4 * a2 * (4 * a2^2 - (C + D)^2) * go)
        )
    Ip_total =
        go / (a2 * (1 - go * x4_p)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * (S1p_o))
    Im_total =
        go / (a2 * (1 - go * x4_m)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * (S1m_o))

    return -(
        T(4) / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        2 * I1_total +
        I2_total
    )
end

"""
Returns the antiderivative \$I_t=\\int\\frac{r^2\\Delta+2Mr(r^2+a^2-a\\lambda)}{\\sqrt{\\Delta\\mathcal{R(r)}}}dr\$ with
 I0 terms.

See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `metric`: Kerr{T} metric
- `roots` : Radial roots
- `λ`  : Reduced azimuthal angular momentum
- `νr` : Radial emission direction (Only necessary for case 1&2 geodesics)
"""
@inline function It_w_I0_terms(metric::Kerr{T}, rs, τ, roots::NTuple{4}, λ, νr) where {T}
    numreals = sum(_isreal2.(roots))

    if numreals == 4 #case 2
        return It_w_I0_terms_case2(metric, rs, τ, real.(roots), λ, νr)
    elseif numreals == 2 #case3
        return It_w_I0_terms_case3(metric, rs, τ, roots, λ)
    else #case4
        return It_w_I0_terms_case4(metric, rs, τ, roots, λ)
    end
end

@inline function It_w_I0_terms_case2(
    metric::Kerr{T},
    rs,
    τ,
    roots::NTuple{4},
    λ,
    νr,
) where {T}
    r1, r2, r3, r4 = roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r43 = r4 - r3
    a = metric.spin
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)

    k = r32 * r41 / (r31 * r42)
    x2_s = √abs((rs - r4) / (rs - r3) * r31 / r41)
    #!(-1 < x2_s < 1)
    !(x2_s < 1) && return T(Inf)

    coef = 2 / √(r31 * r42)
    n = abs(r41 / r31)
    E_s = √(r31 * r42) * JacobiElliptic.E(asin(x2_s), k)
    Π1_s = coef * JacobiElliptic.Pi(n, asin(x2_s), k)

    I0_total = τ

    poly_coefs = (
        r1 * r2 * r3 * r4,
        -r2 * r3 * r4 + r1 * (r2 * (-r3 - r4) - r3 * r4),
        r3 * r4 + r2 * (r3 + r4) + r1 * (r2 + r3 + r4),
        -r1 - r2 - r3 - r4,
        1,
    )

    #equation B37
    I1_total = r3 * I0_total + r43 * (-1)^νr * Π1_s# Removed the logarithmic divergence
    #equation B38
    I2_s = √(evalpoly(rs, poly_coefs)) / (rs - r3) - E_s
    I2_total = -(r1 * r4 + r2 * r3) / 2 * τ + (-1)^νr * I2_s# asymptotic Divergent piece is not included

    # Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `It_inf_case2`)
    Ip_s, Im_s = _case2_Ipm_w_I0_terms(metric, rs, roots, τ, νr)
    Ip_total = -Ip_s
    Im_total = -Im_s

    return (
        4 / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        4 * I0_total +
        2 * I1_total +
        I2_total
    )
end

@inline function It_w_I0_terms_case3(metric::Kerr{T}, rs, τ, roots::NTuple{4}, λ) where {T}
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r21 = real(r21)
    r2 = real(r2)
    r1 = real(r1)
    a = metric.spin
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)
    rp1 = real(rp - r1)
    rp2 = real(rp - r2)
    rm1 = real(rm - r1)
    rm2 = real(rm - r2)

    A2 = abs2(r32)
    B2 = abs2(r31)
    if A2 < zero(T) || B2 < zero(T)
        return T(Inf)
    end
    A, B = √A2, √B2

    k3 = _case3_modulus(A, B, r21)   # A, B, r21 are real here

    temprat = B * (rs - r2) * inv(A * (rs - r1))
    x3_s = clamp(real(((1 - temprat) * inv(1 + temprat))), -1, 1)
    φ_s = acos(x3_s)

    (isnan(φ_s)) && return T(NaN)

    αo = (B + A) / (B - A)

    Π1_s = 2 * r21 * √real(A * B) / (B2 - A2) * R1(αo, φ_s, k3)
    Π2_s = ((2 * r21 * √(A * B) / (B2 - A2))^2) * R2(αo, φ_s, k3)

    C1p_s = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_s, k3)
    C1m_s = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_s, k3)

    I0_total = τ
    # Removed logarithmic divergence
    I1_total = (B * r2 + A * r1) / (B + A) * I0_total - Π1_s
    # Removed linear divergence
    I2_total = (
        (((B * r2 + A * r1) / (B + A))^2) * I0_total -
        2 * (B * r2 + A * r1) / (B + A) * (-Π1_s) - √(A * B) * (-Π2_s)
    ) #+ (B * r2 + A * r1) / (A + B)
    Ip_total = -inv(B * rp2 + A * rp1) * ((B + A) * I0_total - C1p_s)
    Im_total = -inv(B * rm2 + A * rm1) * ((B + A) * I0_total - C1m_s)

    return (
        4 / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        4 * I0_total +
        2 * I1_total +
        I2_total
    )
end

@inline function It_w_I0_terms_case4(metric::Kerr{T}, rs, τ, roots::NTuple{4}, λ) where {T}
    a = metric.spin
    _, r2, _, r4 = roots
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    x4_s = (rs + b1) / a2
    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2

    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    (isnan(x4_s) || isnan(x4_p) || isnan(x4_m)) && return T(NaN)
    S1p_s = S1(gp, atan(x4_s) + atan(go), k4)
    S1m_s = S1(gm, atan(x4_s) + atan(go), k4)

    Π1_s = 2 / (C + D) * (a2 / go * (1 + go^2)) * S1(go, atan(x4_s) + atan(go), k4)
    Π2_s = 2 / (C + D) * (a2 / go * (1 + go^2))^2 * S2(go, atan(x4_s) + atan(go), k4)

    I0_total = τ
    # Removed logarithmic divergence
    I1_total = (a2 / go - b1) * τ - (-Π1_s)

    # Removed linear divergence
    I2_total = ((a2 / go - b1)^2) * τ - 2(a2 / go - b1) * (-Π1_s) + (-Π2_s)
    Ip_total =
        go / (a2 * (1 - go * x4_p)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * (-S1p_s))
    Im_total =
        go / (a2 * (1 - go * x4_m)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * (-S1m_s))

    return (
        4 / (rp - rm) *
        (rp * (rp - a * λ / 2) * Ip_total - rm * (rm - a * λ / 2) * Im_total) +
        4 * I0_total +
        2 * I1_total +
        I2_total
    )# + (logdiv + lineardiv)
end

"""
    radial_inf_integrals(met, roots) -> (I1, I2, Ip, Im)

Radial antiderivatives at the observer (r → ∞) minus their I0 terms. The two halves are available separately:
[`radial_inf_integrals_I12`](@ref) (`I1, I2`: emission time only) and [`radial_inf_integrals_Ipm`](@ref) (`Ip, Im`:
azimuth and time).
"""
@inline radial_inf_integrals(met::Kerr, roots::NTuple{4}) =
    (radial_inf_integrals_I12(met, roots)..., radial_inf_integrals_Ipm(met, roots)...)

"""
    radial_inf_integrals_I12(met, roots) -> (I1, I2)

`I1`, `I2` halves of [`radial_inf_integrals`](@ref).
"""
@inline function radial_inf_integrals_I12(met::Kerr, roots::NTuple{4})
    numreals = sum(_isreal2.(roots))
    numreals == 4 ? radial_inf_integrals_I12_case2(met, roots) :
    numreals == 2 ? radial_inf_integrals_I12_case3(met, roots) :
                    radial_inf_integrals_I12_case4(met, roots)
end

"""
    radial_inf_integrals_Ipm(met, roots) -> (Ip, Im)

`Ip`, `Im` (horizon-pole) halves of [`radial_inf_integrals`](@ref). In case 2 (four real roots) the I0 terms removed are
`I0/(rh − r4)` rather than the B-equations' `I0/(rh − r3)` (see [`Case2PiMinusF`](@ref)), matching
[`radial_w_I0_terms_integrals`](@ref); only differences of the two are meaningful.
"""
@inline function radial_inf_integrals_Ipm(met::Kerr, roots::NTuple{4})
    numreals = sum(_isreal2.(roots))
    numreals == 4 ? radial_inf_integrals_Ipm_case2(met, roots) :
    numreals == 2 ? radial_inf_integrals_Ipm_case3(met, roots) :
                    radial_inf_integrals_Ipm_case4(met, roots)
end

"""
Returns the radial integrals for the case where there are four real roots in the radial potential, with roots outside the horizon.
"""
@inline radial_inf_integrals_case2(metric::Kerr, roots::NTuple{4}) =
    (radial_inf_integrals_I12_case2(metric, roots)..., radial_inf_integrals_Ipm_case2(metric, roots)...)

@inline function radial_inf_integrals_I12_case2(metric::Kerr{T}, roots::NTuple{4}) where {T}
    roots = real.(roots)
    _, _, r3, r4 = roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r43 = r4 - r3

    k = r32 * r41 / (r31 * r42)
    x2_o = √abs(r31 / r41)

    coef = 2 / √(r31 * r42)
    n = abs(r41 / r31)
    E_o = √(r31 * r42) * JacobiElliptic.E(asin(x2_o), k)

    #equation B37
    I1o_m_I0_terms =
        log(16 / (r31 + r42)^2) / 2 + r43 * (coef * regularized_Pi(n, asin(inv(√n)), k))
    #equation B38
    I2o_m_I0_terms = r3 - E_o# asymptotic Divergent piece is not included

    return I1o_m_I0_terms, I2o_m_I0_terms
end

# Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `radial_w_I0_terms_integrals_case2`).
@inline radial_inf_integrals_Ipm_case2(metric::Kerr, roots::NTuple{4}) = _case2_Ipm_observer(metric, real.(roots))

"""
Returns the radial integrals for the case where there are two real roots in the radial potential
"""
@inline radial_inf_integrals_case3(metric::Kerr, roots::NTuple{4}) =
    (radial_inf_integrals_I12_case3(metric, roots)..., radial_inf_integrals_Ipm_case3(metric, roots)...)

# (A, B, A², B², k3, φ_o) of the case-3 observer integrals, shared by both halves.
@inline function _case3_inf_geometry(roots::NTuple{4})
    r21, r31, r32, _, _, _ = _get_root_diffs(roots...)
    A2 = abs2(r32)
    B2 = abs2(r31)
    A, B = √A2, √B2
    (; A, B, A2, B2, k3 = _case3_modulus(A, B, real(r21)), φ_o = acos((A - B) / (A + B)))
end

@inline function radial_inf_integrals_I12_case3(metric::Kerr{T}, roots::NTuple{4}) where {T}
    r1, r2, _, _ = roots
    r21 = r2 - r1
    r1, r2, r21 = real.((r1, r2, r21))
    (; A, B, A2, B2, k3, φ_o) = _case3_inf_geometry(roots)

    αo = (B + A) / (B - A)
    Π1_o = 2 * r21 * √real(A * B) / (B2 - A2) * regularized_R1(αo, φ_o, k3)
    Π2_o = ((2 * r21 * √(A * B) / (B2 - A2))^2) * regularized_R2(αo, φ_o, k3)

    I1o_m_I0_terms = Π1_o + log(16 * r21^2 / ((A2 - B2)^2 + 4 * A * B * r21^2)) / 2
    # Removed linear divergence
    I2o_m_I0_terms = -√(A * B) * Π2_o + (B * r2 + A * r1) / (A + B)

    return I1o_m_I0_terms, I2o_m_I0_terms
end

@inline function radial_inf_integrals_Ipm_case3(metric::Kerr{T}, roots::NTuple{4}) where {T}
    r1, r2, _, _ = roots
    r21 = r2 - r1
    r1, r2, r21 = real.((r1, r2, r21))
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)
    rp1 = rp - r1
    rp2 = rp - r2
    rm1 = rm - r1
    rm2 = rm - r2
    (; A, B, k3, φ_o) = _case3_inf_geometry(roots)

    C1p_o = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_o, k3)
    C1m_o = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_o, k3)

    Ipo_m_I0_terms = -inv(B * rp2 + A * rp1) * C1p_o
    Imo_m_I0_terms = -inv(B * rm2 + A * rm1) * C1m_o

    return Ipo_m_I0_terms, Imo_m_I0_terms
end

"""
Returns the radial integrals for the case where there are no real roots in the radial potential
"""
@inline radial_inf_integrals_case4(metric::Kerr, roots::NTuple{4}) =
    (radial_inf_integrals_I12_case4(metric, roots)..., radial_inf_integrals_Ipm_case4(metric, roots)...)

# (a2, b1, C, D, k4, go) of the two complex-conjugate root pairs, shared by both halves.
@inline function _case4_inf_geometry(roots::NTuple{4}, ::Type{T}) where {T}
    _, r2, _, r4 = roots
    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2
    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    (; a2, b1, C, D, k4, go)
end

@inline function radial_inf_integrals_I12_case4(metric::Kerr{T}, roots::NTuple{4}) where {T}
    (; a2, b1, C, D, k4, go) = _case4_inf_geometry(roots, T)

    Π1_o = 2 / (C + D) * (a2 / go * (1 + go^2)) * regularizedS1(go, T(π / 2) + atan(go), k4) # Divergence is removed, will be added back in the end
    Π2_o =
        2 / (C + D) * (a2 / go * (1 + go^2))^2 * regularizedS2(go, T(π / 2) + atan(go), k4) # Divergence is removed, will be added back in the end

    # Removed logarithmic divergence
    I1o_num = (16 * (1 + go^2 - sqrt((1 + go^2) * (1 + go^2 - k4))) * (1 + go^2 - k4))
    I1o_den = ((C + D)^2 * ((1 + go^2)^2 - k4) * k4 * (1 + sqrt(1 - k4 / (1 + go^2))))
    I1o_m_I0_terms = -Π1_o + log(I1o_num/I1o_den) / 2

    # Removed linear divergence
    I2o_m_I0_terms =
        -2(a2 / go - b1) * Π1_o + Π2_o - (
            (
                16 * a2^4 + (C^2 - D^2)^2 - 8 * (a2^2) * (C^2 + D^2) +
                8 * (a2^3) * (C + D - 2 * b1 * go) +
                2 * a2 * (C + D) * (-(C - D)^2 + 2 * b1 * (C + D) * go)
            ) / (4 * a2 * (4 * a2^2 - (C + D)^2) * go)
        )

    return I1o_m_I0_terms, I2o_m_I0_terms
end

@inline function radial_inf_integrals_Ipm_case4(metric::Kerr{T}, roots::NTuple{4}) where {T}
    spin2 = metric.spin^2
    rp = 1 + √(1 - spin2)
    rm = 1 - √(1 - spin2)
    (; a2, b1, C, D, k4, go) = _case4_inf_geometry(roots, T)

    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    S1p_o = S1(gp, T(π / 2) + atan(go), k4)
    S1m_o = S1(gm, T(π / 2) + atan(go), k4)

    Ipo_m_I0_terms =
        go / (a2 * (1 - go * x4_p)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * S1p_o)
    Imo_m_I0_terms =
        go / (a2 * (1 - go * x4_m)) *
        (-2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * S1m_o)

    return Ipo_m_I0_terms, Imo_m_I0_terms
end

@inline function radial_w_I0_terms_integrals(
    met::Kerr{T},
    rs,
    roots::NTuple{4},
    τ,
    νr,
) where {T}
    numreals = sum(_isreal2.(roots))
    if numreals == 4
        I1, I2, Ip, Im =
            Krang.radial_w_I0_terms_integrals_case2(met, rs, real.(roots), τ, νr)
    elseif numreals == 2
        I1, I2, Ip, Im = Krang.radial_w_I0_terms_integrals_case3(met, rs, roots, τ)
    else
        I1, I2, Ip, Im = Krang.radial_w_I0_terms_integrals_case4(met, rs, roots, τ)
    end
    return I1, I2, Ip, Im
end

"""
Returns the radial integrals for the case where there are four real roots in the radial potential, with roots outside the horizon.
"""
@inline function radial_w_I0_terms_integrals_case2(
    metric::Kerr{T},
    rs,
    roots::NTuple{4},
    τ,
    νr,
) where {T}
    r1, r2, r3, r4 = roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(roots...)
    r43 = r4 - r3
    k = r32 * r41 / (r31 * r42)
    x2_s = √abs((rs - r4) / (rs - r3) * r31 / r41)
    !(x2_s < 1) && return zero(T), zero(T), zero(T), zero(T), zero(T)

    coef = 2 / √(r31 * r42)
    n = abs(r41 / r31)
    E_s = √(r31 * r42) * JacobiElliptic.E(asin(x2_s), k)
    Π1_s = coef * JacobiElliptic.Pi(n, asin(x2_s), k)

    I0_total = τ

    poly_coefs = (
        r1 * r2 * r3 * r4,
        -r2 * r3 * r4 + r1 * (r2 * (-r3 - r4) - r3 * r4),
        r3 * r4 + r2 * (r3 + r4) + r1 * (r2 + r3 + r4),
        -r1 - r2 - r3 - r4,
        1,
    )

    #equation B37
    I1_total = -r3 * I0_total - r43 * (-1)^νr * Π1_s# Removed the logarithmic divergence
    #equation B38
    I2_s = √abs(evalpoly(rs, poly_coefs)) / (rs - r3) - E_s
    I2_total = (r1 * r4 + r2 * r3) / 2 * τ - (-1)^νr * I2_s# asymptotic Divergent piece is not included

    # Ip/Im in the cancellation-free split of `Case2PiMinusF` (paired with `radial_inf_integrals_Ipm_case2`)
    Ip_total, Im_total = _case2_Ipm_w_I0_terms(metric, rs, roots, τ, νr)

    return I1_total, I2_total, Ip_total, Im_total

end

"""
Returns the radial integrals for the case where there are two real roots in the radial potential
"""
@inline function radial_w_I0_terms_integrals_case3(
    metric::Kerr{T},
    rs,
    roots::NTuple{4},
    τ,
) where {T}
    r1, r2, _, _ = roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(roots...)

    r1, r2, r21 = real.((r1, r2, r21))
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)
    rp1 = rp - r1
    rp2 = rp - r2
    rm1 = rm - r1
    rm2 = rm - r2

    A2 = abs2(r32)
    B2 = abs2(r31)
    A, B = √A2, √B2
    k3 = _case3_modulus(A, B, r21)
    temprat = B * (rs - r2) * inv(A * (rs - r1))
    x3_s = real((1 - temprat) * inv(1 + temprat))

    abs(x3_s) > 1 && return zero(T), zero(T), zero(T), zero(T)

    φ_s = acos(x3_s)
    αo = (B + A) / (B - A)
    coef = 2 * r21 * √(A * B) / (B2 - A2)

    Π1_s = coef * R1(αo, φ_s, k3)
    Π2_s = (coef^2) * R2(αo, φ_s, k3)

    C1p_s = _R1_alpha_combined(A, B, rp1, rp2, r21, φ_s, k3)
    C1m_s = _R1_alpha_combined(A, B, rm1, rm2, r21, φ_s, k3)

    I0_total = τ
    # Removed logarithmic divergence
    I1_total = -(B * r2 + A * r1) / (B + A) * I0_total + Π1_s
    # Removed linear divergence
    I2_total = -(
        (((B * r2 + A * r1) / (B + A))^2) * I0_total -
        2 * (B * r2 + A * r1) / (B + A) * (-Π1_s) - √(A * B) * (-Π2_s)
    )
    Ip_total = inv(B * rp2 + A * rp1) * ((B + A) * I0_total - C1p_s)
    Im_total = inv(B * rm2 + A * rm1) * ((B + A) * I0_total - C1m_s)

    return I1_total, I2_total, Ip_total, Im_total
end

"""
Returns the radial integrals for the case where there are no real roots in the radial potential
"""
@inline function radial_w_I0_terms_integrals_case4(
    metric::Kerr{T},
    rs,
    roots::NTuple{4},
    τ,
) where {T}
    _, r2, _, r4 = roots
    a = metric.spin
    a2 = a * a
    rp = 1 + √(1 - a2)
    rm = 1 - √(1 - a2)

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    x4_s = (rs + b1) / a2
    x4_p = (rp + b1) / a2
    x4_m = (rm + b1) / a2

    go = √max((4a2^2 - (C - D)^2) / ((C + D)^2 - T(4) * a2^2), zero(T))
    gp = (go * x4_p - 1) / (go + x4_p)
    gm = (go * x4_m - 1) / (go + x4_m)

    (isnan(x4_s) || isnan(x4_p) || isnan(x4_m)) && return zero(T), zero(T), zero(T), zero(T)
    S1p_s = S1(gp, atan(x4_s) + atan(go), k4)
    S1m_s = S1(gm, atan(x4_s) + atan(go), k4)
    #Fr_s = 2 / (C + D) * JacobiElliptic.F(atan(x4_s) + atan(go), k4)
    Π1_s = 2 / (C + D) * (a2 / go * (1 + go^2)) * S1(go, atan(x4_s) + atan(go), k4)
    Π2_s = 2 / (C + D) * (a2 / go * (1 + go^2))^2 * S2(go, atan(x4_s) + atan(go), k4)

    # Removed logarithmic divergence
    I1_total = -(a2 / go - b1) * τ + (-Π1_s)

    # Removed linear divergence
    I2_total = -((a2 / go - b1)^2) * τ + 2(a2 / go - b1) * (-Π1_s) - (-Π2_s)
    Ip_total =
        -go / (a2 * (1 - go * x4_p)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_p))) * (-S1p_s))
    Im_total =
        -go / (a2 * (1 - go * x4_m)) *
        (τ - 2 / (C + D) * ((1 + go^2) / (go * (go + x4_m))) * (-S1m_s))

    return I1_total, I2_total, Ip_total, Im_total
end

"""
Returns the maximum mino time that can be accrued along a ray.

# Arguments

- `metric` : Kerr metric
- `roots` : Roots of the radial potential
"""
function total_mino_time(metric::Kerr{T}, roots::NTuple{4}) where {T}
    numreals = unsafe_trunc(Int, sum(Krang._isreal2, roots))
    I0_inf = Ir_inf(metric, roots)

    if numreals == 4
        τf = 2I0_inf
    else
        rh = Krang.horizon(metric)
        τf = I0_inf - Krang.Ir_s(metric, rh, roots, true)
    end
    return τf
end

##----------------------------------------------------------------------------------------------------------------------
# Pixel utility functions
##----------------------------------------------------------------------------------------------------------------------

"""
Returns the antiderivative \$I_r=\\int\\frac{dr}{\\sqrt{\\mathcal{R(r)}}}\$.
See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `pix`  : Pixel information
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
- `rs` : Emission radius
"""
function Ir(pix::AbstractPixel, νr::Bool, rs)
    return I0_inf(pix) - Ir_s(metric(pix), rs, roots(pix), νr)
end

"""
Returns the antiderivative \$I_ϕ=\\int\\frac{a(2Mr-a\\lambda)}{\\Delta\\sqrt{\\mathcal{R}(r)}}dr\$.
See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `pix`: SlowLightIntensityPixel
- `rs` : Emission radius
- `τ` : Mino time
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
"""
function Iϕ(pix::AbstractPixel, rs, τ, νr)
    metric = pix.metric
    λtemp = λ(metric, pix.screen_coordinate[1], pix.θo)
    tempIϕ_inf = Iϕ_inf(pix)
    tempIϕ_s = Iϕ_w_I0_terms(metric, rs, τ, pix.roots, νr, λtemp)

    return tempIϕ_inf - tempIϕ_s
end

"""
Returns the antiderivative \$I_t=\\int\\frac{r^2\\Delta+2Mr(r^2+a^2-a\\lambda)}{\\Delta\\sqrt{\\mathcal{R}(r)}}dr\$.
See [`r_potential(x)`](@ref) for an implementation of \$\\mathcal{R}(r)\$.

# Arguments

- `pix`: SlowLightIntensityPixel
- `rs` : Emission radius
- `τ` : Mino time
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
"""
function It(pix::AbstractPixel, rs, τ, νr)
    metric = pix.metric
    λtemp = λ(metric, pix.screen_coordinate[1], pix.θo)
    tempIt_inf = It_inf(pix)

    return tempIt_inf - It_w_I0_terms(metric, rs, τ, pix.roots, λtemp, νr)
end

"""
Return the radial integrals

- `pix`: SlowLightIntensityPixel
- `rs` : Emission radius
- `τ` : Mino time
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
"""
@inline function radial_integrals(pix::AbstractPixel, rs, τ, νr)
    met = metric(pix)
    I1_o, I2_o, Ip_o, Im_o = radial_inf_integrals_m_I0_terms(pix)
    I1_s, I2_s, Ip_s, Im_s = radial_w_I0_terms_integrals(met, rs, pix.roots, τ, νr)
    return τ, I1_o - I1_s, I2_o - I2_s, Ip_o - Ip_s, Im_o - Im_s
end

@inline function _rs_case1_and_2(pix::AbstractPixel, rh, τ::T)::Tuple{T,Bool,Bool} where {T}
    radial_roots = real.(roots(pix))
    _, _, r3, r4 = radial_roots
    _, r31, r32, r41, r42, _ = _get_root_diffs(radial_roots...)

    k = r32 * r41 / (r31 * r42)
    if (rh == r3)
        rh += eps(T)
    end
    err_return = (T(Inf), false, false)
    x2_s = √abs((rh - r4) / (rh - r3) * r31 / r41)
    coef = 2 / √real(r31 * r42)
    Ir_s = !(x2_s < 1) ? zero(T) : coef * JacobiElliptic.F(asin(x2_s), k)

    fo = I0_inf(pix)

    r4 < rh && τ > (fo - Ir_s) && return err_return# invalid case2

    X2 = √(r31 * r42) * (fo - τ) / 2
    if τ > 2fo
        return err_return
    end
    sn = r41 * _sn_acc(X2, k)^2
    return (r31 * r4 - r3 * sn) / (r31 - sn), X2 > zero(T), true
end

@inline function _rs_case3(pix::AbstractPixel, rh, τ::T)::Tuple{T,Bool,Bool} where {T}
    radial_roots = roots(pix)
    r1, r2, _, _ = radial_roots
    r21, r31, r32, r41, r42, _ = _get_root_diffs(radial_roots...)
    r1, r2, r21 = real.((r1, r2, r21))

    err_return = (T(Inf), false, false)
    fo = I0_inf(pix)
    A = √abs2(r32)
    B = √abs2(r31)
    k = _case3_modulus(A, B, r21)
    temprat = B * (rh - r2) / (A * (rh - r1))
    x3_s = clamp(((1 - temprat) / (1 + temprat)), -1, 1)
    coef = 1 * √inv(A * B)
    Ir_s = coef * JacobiElliptic.F((acos(x3_s)), k)
    τ > (fo - Ir_s) && return err_return

    X3 = √(A * B) * real(fo - τ)
    if X3 < zero(T)
        return err_return
    end
    cn = _cn_acc(X3, k)
    num = -A * r1 + B * r2 + (A * r1 + B * r2) * cn
    den = -A + B + (A + B) * cn

    return real(num / den), X3 > zero(T), true
end

@inline function _rs_case4(pix::AbstractPixel, rh, τ::T)::Tuple{T,Bool,Bool} where {T}
    radial_roots = roots(pix)
    _, r2, _, r4 = radial_roots

    a1 = abs(imag(r4))
    a2 = abs(imag(r2))
    b1 = real(r4)
    b2 = real(r2)
    C = sqrt((a1-a2)^2 + (b1-b2)^2)
    D = sqrt((a1+a2)^2 + (b1-b2)^2)
    k4 = 4C * D / (C + D)^2

    go = √max((T(4)a2^2 - (C - D)^2) / ((C + D)^2 - T(4)a2^2), zero(T))
    x4_s = (rh + b1) / a2
    coef = 2 / (C + D)
    Ir_s = coef * JacobiElliptic.F(atan(x4_s) + atan(go), k4)

    fo = I0_inf(pix)
    τ > (fo - Ir_s) && return (T(Inf), false, false)

    X4 = (C + D) / T(2) * (fo - τ)
    sc = _sc_acc(X4, k4)
    num = go - sc
    den = 1 + go * sc

    return -(a2 * num / den + b1), X4 > zero(T), true
end


##----------------------------------------------------------------------------------------------------------------------
# Inclination functions
#
# The polar motion is one Jacobi argument, linear in Mino time, for ordinary (η ≥ 0) and vortical (η < 0) geodesics:
#   w(τ) = (τo + σ·τ)/tempfac,  u = cos²θ ∈ roots u₋ < u₊ of the θ-potential
#   ordinary:  cosθ = √u₊·sn(w|k),             k = u₊/u₋,      turning points at w = (2l+1)K
#   vortical:  cosθ = sign(cosθo)·√u₋·dn(w|k), k = 1 − u₊/u₋, turning points at w = lK
# The θ-side Mino integrals (Gθ = τ, Gϕ = ∫dτ/sin²θ, Gt = ∫cos²θ dτ) are quasi-periodic in w:
#   G = σ·(j·Ĝ + (−1)ʲ·P(sn w) − Go),  j = round(w/2K),
# with P the principal-branch (|w| ≤ K) integral in Carlson form. Between two consecutive turning points θ sweeps its
# whole range once, so a reachable inclination θs is crossed exactly once there.
##----------------------------------------------------------------------------------------------------------------------

# Roots u₋ ≤ u₊ of the θ-potential in u = cos²θ, a²(u − u₊)(u − u₋) = a²u² − B·u − η with B = a² − η − λ², as
# (u₊ ≤ 1, a²u₋, 1 − u₊, D = a²(u₊ − u₋), a²(1 − u₋), u₊ − uo, a²(uo − u₋)): a²-scaled where u₋ diverges at spin 0.
# From (η, λ): the discriminant as (a² + η − λ²)² + 4ηλ² (an exact square at λ = 0), the non-cancelling root directly,
# the other from u₊u₋ = −η/a²; 1 − u₊ = λ²/(a²(1 − u₋)). The distances to the observer's uo are plain differences.
@inline function _θ_roots(a2, η, λ, uo)
    λ2 = λ^2
    B = a2 - η - λ2
    D = √max((a2 + η - λ2)^2 + 4 * η * λ2, zero(B))
    up, um_a2 = B < zero(B) ? (2η / (D - B), (B - D) / 2) : ((B + D) / (2a2), -2a2 * η / (B + D))
    one_m_um_a2 = a2 - um_a2
    (up = min(up, one(up)), um_a2, one_m_up = λ2 / one_m_um_a2, D, one_m_um_a2, d_up = up - uo, ad_um = a2 * uo - um_a2)
end

# The same roots anchored at the observer (pixels), cancellation-free from the screen point: Θ(θo) = β² gives
# a²(u₊ − uo)(uo − u₋) = β²sin²θo, and a²(u₊ + u₋ − 2uo) = a²sin²θo − α² − β² = w (`_screen_wv`), so
# D = √(w² + v²), v = 2a·sinθo·β; u₊ − uo and uo − u₋ are the larger of (D ± w)/2a² directly and the smaller from
# their product (the observer sits at a turning point as β → 0, and near the pole u₊ − u₋ ≪ 1);
# a²(1 − u₋) = a²sin²θo + a²(uo − u₋).
@inline function _θ_roots_observer(met::Kerr, θo, α, β, λ)
    a2 = met.spin^2
    (; s, c, w, v) = _screen_wv(met.spin, α, β, θo)
    s2, c2 = s^2, c^2
    Δ = w
    Pβ = β^2 * s2
    D = √(Δ^2 + v^2)
    d_up, ad_um = Δ >= zero(Δ) ? ((D + Δ) / (2a2), 2a2 * Pβ / (D + Δ)) : (2Pβ / (D - Δ), (D - Δ) / 2)
    one_m_um_a2 = a2 * s2 + ad_um
    (up = min(c2 + d_up, one(c2)), um_a2 = a2 * c2 - ad_um, one_m_up = λ^2 / one_m_um_a2, D, one_m_um_a2, d_up, ad_um)
end

# (sn, cn, dn)(u|m); sn, cn fold accurately near unit modulus (see `_sn_acc`), dn from Pythagoras.
@inline function _jacobi_sncndn(u::T, m::T) where {T}
    sn = _sn_acc(u, m)
    cn = _cn_acc(u, m)
    sn, cn, √max(one(T) - m * sn * sn, zero(T))
end

# Principal-branch (|w| ≤ K) integrals at the Jacobi state (sn, cn², dn²) of w, Carlson form: (w = F(am w|k), Pϕ, Pt).
# `mode`: `nothing` evaluates w only (R_F), `NoEmissionTime()` also Pϕ (+ R_J), `WithEmissionTime()` also Pt (+ R_D);
# the others are NaN.
@inline function _θ_principal(P, sn::T, cn2::T, dn2::T, mode::Union{Nothing,EmissionTimeMode}) where {T}
    rf, _ = JacobiElliptic.CarlsonAlg.DRF(cn2, dn2, one(T))
    w = sn * rf
    isnothing(mode) && return w, T(NaN), T(NaN)
    sn2 = sn * sn
    rj, _ = JacobiElliptic.CarlsonAlg.DRJ(cn2, dn2, one(T), P.p0 + P.p1 * cn2)
    Pϕ = sn * muladd(P.ϕ_rj * sn2, rj, P.ϕ_rf * rf)
    mode isa NoEmissionTime && return w, Pϕ, T(NaN)
    rd, _ = JacobiElliptic.CarlsonAlg.DRD(cn2, dn2, one(T))
    w, Pϕ, sn * muladd(P.t_rd * sn2, rd, P.t_rf * rf)
end

"""
    ThetaMotion{T}

θ side of the null geodesic arriving at screen point (α, β) of an observer at inclination θo, as the Jacobi argument
`w(τ) = (τo + σ·τ)/tempfac` with parameter `k` (see the "Inclination functions" section). Built by [`θ_motion`](@ref);
evaluated at Mino time τ by [`_θ_at`](@ref) and at an inclination crossing by [`_θ_crossing`](@ref).
"""
struct ThetaMotion{T}
    α::T
    β::T
    cosθo::T
    signβ::T            # β < 0 ? -1 : 1 (at β = 0 both directions give the same θ(τ))
    σ::T                # direction of w(τ): signβ, times sign(cosθo) for vortical
    isvortical::Bool
    k::T
    tempfac::T          # 1/√|u₋a²|
    up::T               # u₊ (capped at the pole), u₋, 1 − u₊, u₊ − u₋ (u₋ and u₊ − u₋: vortical only, ∞ at a = 0)
    um::T
    one_m_up::T
    up_m_um::T
    cos_sn::T           # cosθ = cos_sn·sn + cos_dn·dn
    cos_dn::T
    P::NamedTuple{(:p0, :p1, :ϕ_rf, :ϕ_rj, :t_rf, :t_rd),NTuple{6,T}}  # integrands of `_θ_principal`
    τo::T               # Go and Ĝ of (Gθ, Gϕ, Gt); Goθ = τo = tempfac·w(0), Ĝθ = τhat = tempfac·2K
    τhat::T
    Go_ϕ::T
    Ghat_ϕ::T
    Go_t::T
    Ghat_t::T
    onaxis::Bool        # observer within the on-axis window: exact azimuth limit
    pole_grazing::Bool  # 1 − u₊ below the Carlson-R_J resolution: λ·Gϕ → π per pole passage
end

"""
    θ_motion(pix)
    θ_motion(metric, θo, α, β)

[`ThetaMotion`](@ref) of the geodesic through the screen point (α, β) of an observer at inclination θo.
"""
@inline θ_motion(pix::AbstractPixel) = _θ_motion(metric(pix), inclination(pix), η(pix), λ(pix), screen_coordinate(pix)...)
@inline θ_motion(met::Kerr, θo, α, β) = _θ_motion(met, θo, η(met, α, β, θo), λ(met, α, θo), α, β)
# for callers that already hold η = η(met, α, β, θo) and λ = λ(met, α, θo); `NoEmissionTime()` leaves Go_t, Ĝt NaN
@inline _θ_motion(met::Kerr, θo, η, λ, α, β, mode::EmissionTimeMode = WithEmissionTime()) =
    _θ_motion(met, θo, η, λ, α, β, _θ_roots_observer(met, θo, α, β, λ), nothing, mode)

# `roots`: `_θ_roots_observer` or `_θ_roots`. `cached`: the pixel's ((τo, τhat), (Go_ϕ, Ĝϕ), (Go_t, Ĝt)), or `nothing`.
@inline function _θ_motion(met::Kerr, θo, η, λ, α, β, roots, cached, mode::EmissionTimeMode = WithEmissionTime())
    a2 = met.spin^2
    (; up, um_a2, one_m_up, D, one_m_um_a2, d_up, ad_um) = roots
    um, up_m_um, one_m_um = um_a2 / a2, D / a2, one_m_um_a2 / a2   # vortical only (a ≠ 0)
    isvortical = η < zero(η)
    cosθo = cos(θo)
    uo = cosθo^2
    signθo = signbit(cosθo) ? -one(cosθo) : one(cosθo)
    signβ = _signβ(β)
    tempfac = inv(√abs(um_a2))
    if isvortical
        k = -D / um_a2                                           # = 1 − u₊/u₋
        # sn² = (uo − u₋)/(u₊ − u₋), cn² = (u₊ − uo)/(u₊ − u₋)
        sn_o, cn2_o = √clamp(ad_um / D, zero(D), one(D)), clamp(a2 * d_up / D, zero(D), one(D))
        σ = signθo * signβ
        cos_sn, cos_dn = zero(um), signθo * √um
        ϕ_rf = tempfac / one_m_um
        p1 = up_m_um / one_m_um                                  # Π characteristic n = (u₊−u₋)/(1−u₋)
        P = (p0 = one_m_up / one_m_um, p1 = p1, ϕ_rf = ϕ_rf, ϕ_rj = ϕ_rf * p1 / 3,
            t_rf = tempfac * um, t_rd = -tempfac * um * k / 3)    # ∫u dτ = tempfac·u₋·E(am w)
    else
        k = up * a2 / um_a2                                      # = u₊/u₋
        sn_o = clamp(cosθo / √up, -one(up), one(up))
        cn2_o = clamp(d_up / up, zero(up), one(up))              # = 1 − sn_o²
        σ = signβ
        cos_sn, cos_dn = √up, zero(up)
        P = (p0 = one_m_up, p1 = up, ϕ_rf = tempfac, ϕ_rj = tempfac * up / 3,  # Π characteristic n = u₊
            t_rf = zero(up), t_rd = tempfac * up / 3)              # ∫u dτ = tempfac·u₊·(w − E(am w))/k
    end
    (τo, τhat), (Go_ϕ, Ghat_ϕ), (Go_t, Ghat_t) = _θ_observer_integrals(cached, P, k, tempfac, sn_o, cn2_o, 1 - k * sn_o^2, mode)
    T = typeof(tempfac)
    ThetaMotion{T}(α, β, cosθo, signβ, σ, isvortical, k, tempfac, up, um, one_m_up, up_m_um, cos_sn, cos_dn, P,
        τo, τhat, Go_ϕ, Ghat_ϕ, Go_t, Ghat_t, _is_onaxis(θo), one_m_up < 1024 * eps(T)^2)
end

@inline _θ_observer_integrals(cached, P, k, tempfac, sn_o, cn2_o, dn2_o, mode) = cached
@inline function _θ_observer_integrals(::Nothing, P, k, tempfac, sn_o, cn2_o, dn2_o, mode)
    wo, Go_ϕ, Go_t = _θ_principal(P, sn_o, cn2_o, dn2_o, mode)
    K, Kϕ, Kt = _θ_principal(P, one(sn_o), zero(sn_o), 1 - k, mode)   # complete: sn = 1, cn = 0
    (tempfac * wo, 2 * tempfac * K), (Go_ϕ, 2 * Kϕ), (Go_t, 2 * Kt)
end

@inline _θ_w(tm::ThetaMotion, τ) = (tm.τo + tm.σ * τ) / tm.tempfac
@inline _θ_cos(tm::ThetaMotion, sn, dn) = tm.cos_sn * sn + tm.cos_dn * dn
# polar direction (νθ ⟺ cosθ increasing in τ): d cosθ/dτ ∝ signβ·cn (ordinary), signβ·sn·cn (vortical)
@inline _θ_νθ(tm::ThetaMotion, sn, cn) = tm.signβ * cn * (tm.isvortical ? sn : one(sn)) > zero(sn)

# (Gθ, Gϕ, Gt) at quasi-period j, s = ±1 the sign of the principal branch, (sn, cn², dn²) its Jacobi state.
@inline function _θ_G(tm::ThetaMotion{T}, j, s, sn::T, cn2::T, dn2::T, mode::EmissionTimeMode) where {T}
    w, Pϕ, Pt = _θ_principal(tm.P, sn, cn2, dn2, mode)
    (tm.σ * (muladd(j, tm.τhat, s * tm.tempfac * w) - tm.τo),
        tm.σ * (muladd(j, tm.Ghat_ϕ, s * Pϕ) - tm.Go_ϕ),
        tm.σ * (muladd(j, tm.Ghat_t, s * Pt) - tm.Go_t))
end

# (Gϕ, Gt, j) at Mino time τ from the Jacobi state (sn, cn, dn) of w(τ) (fresh, or iterated by addition formulas)
@inline function _θ_G_τ(tm::ThetaMotion{T}, τ::T, sn::T, cn::T, dn::T, mode::EmissionTimeMode) where {T}
    j = round((tm.τo + tm.σ * τ) / tm.τhat)
    _, Gϕ, Gt = _θ_G(tm, j, iszero(rem(j, 2)) ? one(T) : -one(T), sn, cn * cn, dn * dn, mode)
    Gϕ, Gt, j
end

"""
    _θ_at(tm, τ, mode) -> (cosθ, νθ, Gϕ, Gt, j)

θ side at Mino time τ: the Jacobi state of `w(τ)` gives cosθ and the polar direction; `Gϕ`, `Gt` as in `_θ_principal`
(`NoEmissionTime()`: `Gt` is NaN). `|j|` counts the pole passages.
"""
@inline function _θ_at(tm::ThetaMotion{T}, τ::T, mode::EmissionTimeMode) where {T}
    sn, cn, dn = _jacobi_sncndn(_θ_w(tm, τ), tm.k)
    Gϕ, Gt, j = _θ_G_τ(tm, τ, sn, cn, dn, mode)
    _θ_cos(tm, sn, dn), _θ_νθ(tm, sn, cn), Gϕ, Gt, j
end

# λ·Gϕ with its degenerate limits: on-axis observer (screen azimuth + π per completed θ period), and a pole-grazing
# ray of an off-axis observer (π per pole passage, |j| of them; the sign is irrelevant mod 2π).
@inline _λGϕ(tm::ThetaMotion{T}, λ, Gϕ, j, τ) where {T} =
    tm.onaxis ? _onaxis_λGϕ_limit(tm.α, tm.β, tm.cosθo, floor(τ / tm.τhat)) :
    tm.pole_grazing ? j * T(π) :
    λ * Gϕ

# Image labels of an inclination crossing. m = n + isindir is the number of θ turning points passed before it (one
# crossing between consecutive turning points); m₀ = 1 when the ray must turn before first reaching θs. Inside the
# cone (|cosθs| < |cosθo|) isindir = m₀ and n counts the crossings; outside it every n ≡ m₀ (mod 2) has a direct
# (isindir = false) and an indirect image.
@inline _θ_m0(tm::ThetaMotion, cosθs) =
    tm.σ * (tm.isvortical ? cosθs^2 - tm.cosθo^2 : cosθs - tm.cosθo) >= zero(cosθs) ? 0 : 1
@inline _θ_isindir(tm::ThetaMotion, cosθs, m, m0) = abs(cosθs) < abs(tm.cosθo) ? m0 == 1 : isodd(m - m0)

"""
    _θ_crossing(tm, θs, isindir, n, mode) -> (; ok, G = (Gθ, Gϕ, Gt), Ps = principal (Gθ, Gϕ, Gt) at θs, j, νθ)

The crossing of inclination θs labelled `(isindir, n)` (see `_θ_isindir`); `Gθ` is its Mino time. `ok = false` when θs
is out of reach or the label names no crossing.
"""
@inline function _θ_crossing(tm::ThetaMotion{T}, θs::T, isindir, n, mode::Union{Nothing,EmissionTimeMode}) where {T}
    sinθs, cosθs = sincos(θs)
    sinθs2 = sinθs^2
    # principal Jacobi state where θ = θs (sn ≥ 0 for vortical), u₊ − cos²θs = sin²θs − (1 − u₊)
    if tm.isvortical
        cn2 = max(sinθs2 - tm.one_m_up, zero(T)) / tm.up_m_um
        sn2 = cn2 > one(T) / 2 ? (cosθs^2 - tm.um) / tm.up_m_um : 1 - cn2
        reachable = (zero(T) < sn2 < one(T)) & ((cosθs < zero(T)) == (tm.cos_dn < zero(T)))
        sn = √max(sn2, zero(T))
    else
        sn = cosθs / √tm.up
        cn2 = max(sinθs2 - tm.one_m_up, zero(T)) / tm.up
        reachable = -one(T) < sn < one(T)
    end
    m0 = _θ_m0(tm, cosθs)
    m = n + isindir
    ok = reachable & (m >= m0) & (isindir == _θ_isindir(tm, cosθs, m, m0))
    l = tm.σ * m                       # turning-point interval of the crossing, in w
    s = iszero(rem(l, 2)) ? one(T) : -one(T)
    j = tm.isvortical ? ceil(l / 2) : l
    w, Pϕ, Pt = _θ_principal(tm.P, sn, cn2, one(T) - tm.k * sn^2, mode)
    G = (tm.σ * (muladd(j, tm.τhat, s * tm.tempfac * w) - tm.τo),
        tm.σ * (muladd(j, tm.Ghat_ϕ, s * Pϕ) - tm.Go_ϕ),
        tm.σ * (muladd(j, tm.Ghat_t, s * Pt) - tm.Go_t))
    (; ok, G, Ps = (tm.tempfac * w, Pϕ, Pt), j, νθ = (tm.signβ > zero(T)) == iseven(m))
end

"""
Mino time of trajectory between two inclinations for a given screen coordinate

# Arguments 

- `pix` : Pixel information
- `θs` : Emission inclination
- `isindir` : Is the path direct or indirect?
- `n` : nth image in orde of amount of minotime traversed
"""
function mino_time(pix::AbstractPixel, θs, isindir, n)
    return Gθ(pix, θs, isindir, n)[1]
end

# (G, principal G at θs, Go, Ĝ, isvortical, ok) of the i-th θ-side integral (Gθ, Gϕ, Gt) at a labelled crossing.
@inline function _G_labelled(pix::AbstractPixel, θs::T, isindir, n, i, mode) where {T}
    tm = θ_motion(pix)
    c = _θ_crossing(tm, θs, isindir, n, mode)
    Go, Ghat = ((tm.τo, tm.τhat), (tm.Go_ϕ, tm.Ghat_ϕ), (tm.Go_t, tm.Ghat_t))[i]
    c.ok ? (c.G[i], c.Ps[i], Go, Ghat, tm.isvortical, true) : (zero(T), zero(T), Go, Ghat, tm.isvortical, false)
end

"""
Returns the antiderivative \$G_\\theta=\\int\\frac{d\\theta}{\\sqrt{\\Theta(\\theta)}}\$.
See [`θ_potential(x)`](@ref) for an implementation of \$\\Theta(\theta)\$.

# Arguments 

- `pix` : Pixel information
- `θs` : Emission inclination
- `isindir` : Is the path direct or indirect?
- `n` : nth image ordered by minotime
"""
@inline Gθ(pix::AbstractPixel, θs, isindir, n) = _G_labelled(pix, θs, isindir, n, 1, nothing)
@inline Gϕ(pix::AbstractPixel, θs, isindir, n) = _G_labelled(pix, θs, isindir, n, 2, NoEmissionTime())
@inline Gt(pix::AbstractPixel, θs, isindir, n) = _G_labelled(pix, θs, isindir, n, 3, WithEmissionTime())

# principal Gθ at the inclination reached at Mino time τ
Gs(pix::AbstractPixel, τ) = emission_inclination(pix, τ)[2]

##----------------------------------------------------------------------------------------------------------------------
# SlowLightIntensityCachedPixel utility functions
##----------------------------------------------------------------------------------------------------------------------

# (Go, Ĝ) of Gθ, Gϕ, Gt from (θo, η, λ) alone, with the cancellations near turning points and the pole that pixels
# avoid by passing the screen point to `θ_motion`
@inline _θ_motion_noβ(met::Kerr, θo, η, λ) =
    _θ_motion(met, θo, η, λ, zero(θo), zero(θo), _θ_roots(met.spin^2, η, λ, cos(θo)^2), nothing)
@inline _absGθo_Gθhat(met::Kerr, θo, η, λ) = (tm = _θ_motion_noβ(met, θo, η, λ); (tm.τo, tm.τhat))
@inline _absGϕo_Gϕhat(met::Kerr, θo, η, λ) = (tm = _θ_motion_noβ(met, θo, η, λ); (tm.Go_ϕ, tm.Ghat_ϕ))
@inline _absGto_Gthat(met::Kerr, θo, η, λ) = (tm = _θ_motion_noβ(met, θo, η, λ); (tm.Go_t, tm.Ghat_t))
