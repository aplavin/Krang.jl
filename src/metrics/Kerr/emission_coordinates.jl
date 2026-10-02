# Follows the Formalism of Gralla & Lupsasca (https://arxiv.org/pdf/1910.12881.pdf).
# Functions generically return 0 when the emission coordinates do not exist for a given screen coordinate to play nice 
# with Enzyme's AD.

export emission_radius,
    emission_inclination,
    emission_coordinates_fast_light,
    emission_coordinates,
    emission_coordinates!

function emission_coordinates!(
    coordinates::Array{T,3},
    camera::AbstractCamera,
    τ::T,
) where {T}
    for I in CartesianIndices(camera.screen.pixels)
        coordinates[:, I] .= emission_coordinates(camera.screen.pixels[I], τ)[1:4]
    end
end


"""
Emission radius for point originating at inclination θs whose nth order image appears at the screen coordinate (`α`, `β`). 
Returns 0 if the emission coordinates do not exist for that screen coordinate.

# Arguments

- `pix` : Pixel information 
- `θs` : Emission inclination
- `isindir` : Is emission to observer direct or indirect
- `n` : Image index
"""
@inline function emission_radius(pix::Krang.AbstractPixel, θs::T, isindir, n) where {T}
    c = _θ_crossing(θ_motion(pix), θs, isindir, n, nothing)
    c.ok || return (zero(T), true, true, 0, false)
    ans, νr, numreals, issuccess = @inline emission_radius(pix, c.G[1])
    return ans, νr, c.νθ, numreals, issuccess
end

"""
Emission radius for point originating at at Mino time τ whose image appears at the screen coordinate (`α`, `β`). 
Returns 0 if the emission coordinates do not exist for that screen coordinate.

# Arguments

-`pix` : Pixel information
- `τ` : Mino time
"""
@inline function emission_radius(pix::AbstractPixel, τ::T)::Tuple{T,Bool,Int,Bool} where {T}
    met = metric(pix)
    a = met.spin
    ans = zero(T)
    νr = true

    rh = one(T) + √(one(T) - a^2)

    numreals = sum(Int.(_isreal2.(roots(pix))))

    if numreals == 4 #case 1 & 2
        ans, νr, issuccess = _rs_case1_and_2(pix, rh, τ)
    elseif numreals == 2 #case3
        ans, νr, issuccess = _rs_case3(pix, rh, τ)
    else #case 4
        ans, νr, issuccess = _rs_case4(pix, rh, τ)
    end
    return ans, νr, numreals, issuccess
end

"""
Emission inclination for a point originating at radius `rs` whose image appears at screen coordinate (`α`, `β`).

# Arguments

- `pix` : Pixel information
- `rs` : Emission radius
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
"""
@inline function emission_inclination(pix::AbstractPixel, rs, νr)
    return emission_inclination(pix, Ir(pix, νr, rs))
end

"""
Emission inclination for point at Mino time τ whose image appears at screen coordinate (`α`, `β`).
Returns `(θs, τs, τo, τhat, n, isindir)`: `τs` the principal Gθ at θs, `τo`/`τhat` the observer's Gθ and its
half-orbit, and the image labels for which `Gθ(pix, θs, isindir, n)` is τ.

# Arguments

- `pix` : Pixel information
- `τ` : Mino Time
"""
@inline function emission_inclination(pix::AbstractPixel, τ::T) where {T}
    tm = θ_motion(pix)
    sn, cn, dn = JacobiElliptic.ellipj(_θ_w(tm, τ), tm.k)
    cosθs = clamp(_θ_cos(tm, sn, dn), -one(T), one(T))
    # turning points passed: one per w-interval [lK, (l+1)K] (vortical) or [(2l−1)K, (2l+1)K] (ordinary)
    x = (tm.τo + tm.σ * τ) / tm.τhat
    m = unsafe_trunc(Int, abs(tm.isvortical ? floor(2x) : round(x)))
    m0 = iszero(m) ? 0 : _θ_m0(tm, cosθs)
    isindir = _θ_isindir(tm, cosθs, m, m0)
    w, _, _ = _θ_principal(tm.P, tm.isvortical ? abs(sn) : sn, cn * cn, dn * dn, nothing)
    return acos(cosθs), tm.tempfac * w, tm.τo, tm.τhat, m - isindir, isindir
end

"""
Emission azimuth for point at Mino time τ whose image appears at screen coordinate (`α`, `β`).

# Arguments

- `pix` : Pixel information
- `θs` : Emission Inclination
- `rs` :Emission radius
- `τ` : Mino Time
- `νr` : Sign of radial velocity direction at emission. This is always positive for case 3 and case 4 geodesics.
"""
@inline function emission_azimuth(pix::AbstractPixel, θs, rs, τ, νr, isindir, n)
    tm = θ_motion(pix)
    c = _θ_crossing(tm, θs, isindir, n, NoEmissionTime())
    return Iϕ(pix, rs, τ, νr) + _λGϕ(tm, λ(pix), c.G[2], c.j, τ)
end

# Radial part of the emission azimuth at (rs, τ); needs no time integrals of the pixel.
@inline function _radial_ϕ(pix::AbstractPixel, rs, τ, νr)
    a = metric(pix).spin
    half_aλ = a * λ(pix) / 2
    _, _, Ip_s, Im_s = radial_w_I0_terms_integrals(metric(pix), rs, roots(pix), τ, νr)
    Ip = Ip_inf_m_I0_terms(pix) - Ip_s
    Im = Im_inf_m_I0_terms(pix) - Im_s
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)
    return 2a / (rp - rm) * ((rp - half_aλ) * Ip - (rm - half_aλ) * Im)
end

# Radial parts (It, Iϕ) of the emission time and azimuth at (rs, τ).
@inline function _radial_tϕ(pix::AbstractPixel, rs, τ, νr)
    a = metric(pix).spin
    half_aλ = a * λ(pix) / 2
    I0, I1, I2, Ip, Im = @inline radial_integrals(pix, rs, τ, νr)
    rp = 1 + √(1 - a^2)
    rm = 1 - √(1 - a^2)
    It = 4 / (rp - rm) * (rp * (rp - half_aλ) * Ip - rm * (rm - half_aλ) * Im) + 4 * I0 + 2 * I1 + I2
    Iϕ = 2a / (rp - rm) * ((rp - half_aλ) * Ip - (rm - half_aλ) * Im)
    return It, Iϕ
end

"""
Emission radius and azimuthal angle for point originating at inclination θs whose nth order image appears at the screen 
coordinate (`α`, `β`) for an observer located at inclination θo.

# Arguments

- `pix` : Pixel information
- `θs` : Emission Inclination
- `isindir` : Whether emission to observer is direct or indirect
- `n` : Image index
"""
@inline function emission_coordinates_fast_light(pix::AbstractPixel, θs::T, isindir, n) where {T}
    # NB: I do not return θs since it is already known, and returning it might encourage bad coding errors
    err_return = (zero(T), zero(T), false, false, false)
    tm = θ_motion(pix)
    c = _θ_crossing(tm, θs, isindir, n, NoEmissionTime())
    c.ok || return err_return
    τ = c.G[1]
    rs, νr, _, issuccess = emission_radius(pix, τ)
    issuccess || return err_return
    return rs, _radial_ϕ(pix, rs, τ, νr) + _λGϕ(tm, λ(pix), c.G[2], c.j, τ), νr, c.νθ, true
end

"""
Ray trace a point that appears at the screen coordinate (`α`, `β`) for an observer located at inclination θo

# Arguments

- `pix` : Pixel information
- `τ` : Mino Time
"""
@inline function emission_coordinates_fast_light(pix::AbstractPixel, τ::T) where {T}
    err_return = (zero(T), zero(T), zero(T), true, true, false)
    rs, νr, _, issuccess = @inline emission_radius(pix, τ)
    issuccess || return err_return
    tm = θ_motion(pix)
    cosθs, νθ, Gϕ, _, j = _θ_at(tm, τ, NoEmissionTime())
    return rs, acos(clamp(cosθs, -one(T), one(T))), _radial_ϕ(pix, rs, τ, νr) + _λGϕ(tm, λ(pix), Gϕ, j, τ), νr, νθ, true
end

"""
Emission radius and azimuthal angle for point originating at inclination θs whose nth order image appears at the screen
coordinate (`α`, `β`) for an observer located at inclination θo.

# Arguments

- `pix` : Pixel information
- `θs` : Emission Inclination
- `isindir` : Whether emission to observer is direct or indirect
- `n` : Image index
"""
@inline function emission_coordinates(pix::AbstractPixel, θs::T, isindir, n) where {T}
    err_return = (zero(T), zero(T), zero(T), false, false, false)
    tm = θ_motion(pix)
    c = _θ_crossing(tm, θs, isindir, n, WithEmissionTime())
    c.ok || return err_return
    τ = c.G[1]
    rs, νr, _, issuccess = @inline emission_radius(pix, τ)
    issuccess || return err_return
    It, Iϕ = _radial_tϕ(pix, rs, τ, νr)
    a = metric(pix).spin
    return It + a^2 * c.G[3], rs, Iϕ + _λGϕ(tm, λ(pix), c.G[2], c.j, τ), νr, c.νθ, true
end

"""
Ray trace a point that appears at the screen coordinate (`α`, `β`) for an observer located at inclination θo

# Arguments

- `pix` : Pixel information
- `τ` : Mino Time
"""
@inline function emission_coordinates(pix::AbstractPixel, τ::T) where {T}
    err_return = (zero(T), zero(T), zero(T), zero(T), true, true, false)
    rs, νr, _, issuccess = @inline emission_radius(pix, τ)
    issuccess || return err_return
    tm = θ_motion(pix)
    cosθs, νθ, Gϕ, Gt, j = _θ_at(tm, τ, WithEmissionTime())
    It, Iϕ = _radial_tϕ(pix, rs, τ, νr)
    a = metric(pix).spin
    return It + a^2 * Gt, rs, acos(clamp(cosθs, -one(T), one(T))), Iϕ + _λGϕ(tm, λ(pix), Gϕ, j, τ), νr, νθ, true
end

function θs(metric::Kerr, α, β, θo, τ)
    tm = θ_motion(metric, θo, α, β)
    sn, _, dn = JacobiElliptic.ellipj(_θ_w(tm, τ), tm.k)
    return acos(clamp(_θ_cos(tm, sn, dn), -one(sn), one(sn)))
end
