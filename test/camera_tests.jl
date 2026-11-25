@testset "Camera" begin
    met = Krang.Kerr(0.0)
    α = √27 * cos(π / 4)
    β = √27 * sin(π / 4)
    θo = π / 4
    crit_roots = (-6.0 + 0im, 0.0 + 0im, 3.0 + 0im, 3.0 + 0im)
    @testset "Abstract Camera" begin

        @testset "Abstract Pixel" begin
            struct TestPixel{T} <: Krang.AbstractPixel
                metric::Kerr{T}
                screen_coordinate::NTuple{2,T}
                θo::T
                function TestPixel(met::Kerr{T}, α, β, θo) where {T}
                    new{T}(met, (α, β), θo)
                end
            end
            abspix = TestPixel(met, α, β, θo)

            @test Krang.screen_coordinate(abspix) == (α, β)
            @test Krang.inclination(abspix) == θo
            @test Krang.η(abspix) == Krang.η(met, α, β, θo)
            @test Krang.λ(abspix) == Krang.λ(met, α, θo)
            @test max((abs.(Krang.roots(abspix) .- crit_roots))...) ≈ 0.0 atol = 1e-5
            @test Krang.I0_inf(abspix) ≈ Krang.Ir_inf(met, crit_roots)
            @test Krang.Ir_inf(abspix) ≈ Krang.Ir_inf(met, crit_roots)
        end
    end

    @testset "Intensity Camera" begin
        intcamera = Krang.IntensityCamera(met, -√27, √27, -√27, √27, θo, 10)
        intscreen = intcamera.screen

        @testset "Intensity Pixel" begin
            intpix = Krang.IntensityPixel(met, α, β, θo)
            # b = √27 is on the critical curve: the pixel traces its escaping neighbour (`traced_screen_point`)
            αβ = (α, β) .* nextfloat(1.0)

            @test Krang.screen_coordinate(intpix) == αβ
            @test Krang.inclination(intpix) == θo
            @test Krang.η(intpix) == Krang.η(met, αβ..., θo)
            @test Krang.λ(intpix) == Krang.λ(met, αβ[1], θo)
            @test max((abs.(Krang.roots(intpix) .- crit_roots))...) ≈ 0.0 atol = 1e-5
            @test isinf(Krang.Ir_inf(met, crit_roots)) && isfinite(Krang.I0_inf(intpix))
            @test Krang.Ir_inf(intpix) == Krang.I0_inf(intpix)
        end

        @testset "Intensity Screen" begin
            intscreen = Krang.IntensityScreen(met, -√27, √27, -√27, √27, θo, 10)
            @test isconcretetype(eltype(intscreen.pixels))
        end

    end

    @testset "Slow-light screen storage" begin
        screen = Krang.SlowLightIntensityScreen(
            Krang.Kerr(0.5),
            -1.0,
            1.0,
            -1.0,
            1.0,
            θo,
            2,
        )
        @test isconcretetype(eltype(screen.pixels))
    end

    @testset "MinoTimePixel ($T)" for T in (Float64, Float32)
        met = Krang.Kerr(T(0.9))
        # radial cases 2, 3, 4 (and vortical) at θo = 60° and 20°
        for (α, β, θod) in ((5.0, 5.0, 60.0), (2.0, 1.0, 60.0), (1.0, -3.0, 60.0), (0.3, -0.2, 20.0), (-0.5, 0.4, 45.0))
            α, β, θo = T(α), T(β), T(deg2rad(θod))
            ref = Krang.SlowLightIntensityPixel(met, α, β, θo)
            pt = Krang.MinoTimePixel(Krang.WithEmissionTime(), met, α, β, θo)
            ps = Krang.MinoTimePixel(Krang.NoEmissionTime(), met, α, β, θo)
            @test pt isa Krang.MinoTimePixel{Krang.WithEmissionTime} && ps isa Krang.MinoTimePixel{Krang.NoEmissionTime}
            for p in (pt, ps)
                @test (p.roots, p.I0_inf, p.total_mino_time, p.Ip_inf_m_I0_terms, p.Im_inf_m_I0_terms) ===
                      (ref.roots, ref.I0_inf, ref.total_mino_time, ref.Ip_inf_m_I0_terms, ref.Im_inf_m_I0_terms)
                @test Krang.absGϕo_Gϕhat(p) === ref.absGϕo_Gϕhat && Krang.absGθo_Gθhat(p) === ref.absGθo_Gθhat
            end
            @test (Krang.I1_inf_m_I0_terms(pt), Krang.I2_inf_m_I0_terms(pt)) === (ref.I1_inf_m_I0_terms, ref.I2_inf_m_I0_terms)
            @test Krang.absGto_Gthat(pt) === ref.absGto_Gthat
            # the cached θ side is the uncached one, bit for bit
            @test isequal(Krang.θ_motion(pt), Krang.θ_motion(met, θo, α, β))
            @test isequal(Krang.θ_motion(ps), Krang._θ_motion(met, θo, ps.η, ps.λ, α, β, Krang.NoEmissionTime()))
            @test isnan(Krang.θ_motion(ps).Go_t)
            τ = T(0.6) * pt.total_mino_time
            @test isequal(Krang.emission_coordinates(pt, τ), Krang.emission_coordinates(ref, τ))
            @test isequal(Krang.emission_coordinates_fast_light(ps, τ), Krang.emission_coordinates_fast_light(ref, τ))
            # without the emission time: t is NaN, the rest unchanged
            cs = Krang.emission_coordinates(ps, τ)
            @test isnan(cs[1]) && isequal(cs[2:4], Krang.emission_coordinates(ref, τ)[2:4])
        end

        # sweep over spins, inclinations and screen points, both modes: the cached quantities equal
        # SlowLightIntensityPixel's (isequal: degenerate points give NaN on both sides)
        common(p) = (p.roots, p.I0_inf, p.total_mino_time, p.Ip_inf_m_I0_terms, p.Im_inf_m_I0_terms,
            Krang.absGϕo_Gϕhat(p), Krang.absGθo_Gθhat(p), p.η, p.λ)
        timeq(p) = (Krang.I1_inf_m_I0_terms(p), Krang.I2_inf_m_I0_terms(p), Krang.absGto_Gthat(p))
        function check_sweep(met, α, β, θo)
            ref = Krang.SlowLightIntensityPixel(met, α, β, θo)
            pt = Krang.MinoTimePixel(Krang.WithEmissionTime(), met, α, β, θo)
            ps = Krang.MinoTimePixel(Krang.NoEmissionTime(), met, α, β, θo)
            @test isequal(common(pt), common(ref)) && isequal(common(ps), common(ref))
            @test isequal(timeq(pt), timeq(ref))
            @test isnan(Krang.θ_motion(ps).Go_t)
            return count(Krang._isreal2, ref.roots)
        end
        numreals = [check_sweep(Krang.Kerr(T(a)), α, β, T(θo))
                    for a in (0.1, 0.5, 0.94), θo in (π / 36, π / 6, π / 3, π / 2 - 0.05, 2π / 3),
                        α in range(T(-8), T(8), length=17), β in range(T(-8), T(8), length=17)]
        @test 4 in numreals && 2 in numreals
        # vortical pixels
        for (α, β, θod, a) in ((-0.15873016, 0.15873016, 20.0, 0.7), (0.3, 0.05, 30.0, 0.9))
            @test check_sweep(Krang.Kerr(T(a)), T(α), T(β), T(deg2rad(θod))) == 0
        end
    end

    @testset "Screen point on the critical curve within rounding" begin
        # Float32, a = 0.94, θo = 17°: the radial potential at (5.5062294, 0) has an exact double root
        met, θo = Krang.Kerr(0.94f0), Float32(deg2rad(17))
        @test Krang.get_radial_roots(met, 5.5062294f0, 0f0, θo)[3:4] == (2.9364638f0, 2.9364638f0)
        tp = Krang.traced_screen_point(met, 5.5062294f0, 0f0, θo)
        @test (tp.α, tp.β) === (5.50623f0, 0f0)   # one ulp outward: escaping side
        @test real.(tp.roots[3:4]) == (2.9357736f0, 2.9371545f0)
        for P in (Krang.IntensityPixel, Krang.SlowLightIntensityPixel, (a...) -> Krang.MinoTimePixel(Krang.NoEmissionTime(), a...))
            pix = P(met, 5.5062294f0, 0f0, θo)
            @test pix.screen_coordinate === (5.50623f0, 0f0)
            @test pix.total_mino_time ≈ 3.9257867f0
        end
        # any other point is traced as is
        @test Krang.traced_screen_point(met, 7f0, 1f0, θo) ===
              (; α = 7f0, β = 1f0, roots = Krang.get_radial_roots(met, 7f0, 1f0, θo))
    end
end
