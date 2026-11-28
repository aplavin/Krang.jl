export NoEmissionTime, WithEmissionTime, MinoTimePixel

"""
    $TYPEDEF

Pixel caching what Mino-time-parametrized emission coordinates `τ ↦ (t, r, θ, ϕ)` need from the observer end of the
ray: the radial roots, `I0_inf`, the total Mino time, the `Ip`/`Im` radial integrals and the θ side
([`ThetaMotion`](@ref)). With [`WithEmissionTime`](@ref) it also caches the `I1`/`I2` radial integrals (and the θ side
includes the time integrals); with [`NoEmissionTime`](@ref) the time accessors are not defined for it.
"""
struct MinoTimePixel{M<:EmissionTimeMode,T,TT<:Union{Nothing,NTuple{2,T}}} <: AbstractPixel
    metric::Kerr{T}
    screen_coordinate::NTuple{2,T}
    θo::T
    η::T
    λ::T
    roots::NTuple{4,Complex{T}}
    I0_inf::T
    total_mino_time::T
    Ip_inf_m_I0_terms::T
    Im_inf_m_I0_terms::T
    θ::ThetaMotion{T}
    "`(I1_inf_m_I0_terms, I2_inf_m_I0_terms)` with [`WithEmissionTime`](@ref), `nothing` otherwise"
    I12_inf_m_I0_terms::TT
end

"""
    MinoTimePixel(mode::EmissionTimeMode, met::Kerr, α, β, θo)

[`MinoTimePixel`](@ref) for the screen point `(α, β)` of an observer at inclination `θo`, traced at
[`traced_screen_point`](@ref).
"""
function MinoTimePixel(mode::M, met::Kerr{T}, α, β, θo) where {M<:EmissionTimeMode,T}
    (; α, β, roots) = traced_screen_point(met, α, β, θo)
    η = Krang.η(met, α, β, θo)
    λ = Krang.λ(met, α, θo)
    Ip, Im = radial_inf_integrals_Ipm(met, roots)
    I0_inf = Ir_inf(met, roots)
    MinoTimePixel{M,T,_I12_type(mode, T)}(met, (α, β), θo, η, λ, roots, I0_inf, total_mino_time(met, roots, I0_inf),
        Ip, Im, _θ_motion(met, θo, η, λ, α, β, mode), _I12_terms(mode, met, roots))
end

_I12_type(::NoEmissionTime, _) = Nothing
_I12_type(::WithEmissionTime, T) = NTuple{2,T}
_I12_terms(::NoEmissionTime, _...) = nothing
_I12_terms(::WithEmissionTime, met, roots) = radial_inf_integrals_I12(met, roots)

@inline metric(pix::MinoTimePixel) = pix.metric
@inline screen_coordinate(pix::MinoTimePixel) = pix.screen_coordinate
@inline inclination(pix::MinoTimePixel) = pix.θo
@inline η(pix::MinoTimePixel) = pix.η
@inline λ(pix::MinoTimePixel) = pix.λ
@inline roots(pix::MinoTimePixel) = pix.roots
@inline I0_inf(pix::MinoTimePixel) = pix.I0_inf
@inline Ir_inf(pix::MinoTimePixel) = pix.I0_inf
@inline total_mino_time(pix::MinoTimePixel) = pix.total_mino_time
@inline Ip_inf_m_I0_terms(pix::MinoTimePixel) = pix.Ip_inf_m_I0_terms
@inline Im_inf_m_I0_terms(pix::MinoTimePixel) = pix.Im_inf_m_I0_terms
@inline θ_motion(pix::MinoTimePixel) = pix.θ

@inline I1_inf_m_I0_terms(pix::MinoTimePixel{WithEmissionTime}) = pix.I12_inf_m_I0_terms[1]
@inline I2_inf_m_I0_terms(pix::MinoTimePixel{WithEmissionTime}) = pix.I12_inf_m_I0_terms[2]
@inline radial_inf_integrals_m_I0_terms(pix::MinoTimePixel{WithEmissionTime}) =
    (pix.I12_inf_m_I0_terms..., pix.Ip_inf_m_I0_terms, pix.Im_inf_m_I0_terms)

