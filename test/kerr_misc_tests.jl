@testset "Utility Functions" begin
    met = Krang.Kerr(0.9)
    ηtemp = η(met, 5.0, 5.0, π / 4)
    λtemp = λ(met, 5.0, π / 4)
    @test ^(-4.0 + 5.0im, 1 / 5) ≈ (-4.0 + 5.0im)^(1 / 5)
    @test abs(^(-4.0 + 0im, 1 / 5)) ≈ abs((-4.0 + 0.0im)^(1 / 5))
    @test Krang._isreal2(1.0 + 0.0im) == true
    @test λtemp == -5.0 * sin(π / 4)
    @test ηtemp == (25.0 - 0.9^2) * cos(π / 4)^2 + 25.0
    @test θ_potential(met, ηtemp, λtemp, π / 4) ≈ β(met, λtemp, ηtemp, π / 4)^2
    @test α(met, λtemp, π / 4) ≈ -λtemp / sin(π / 4)

    @testset "pole (θ=0,π) regularization" begin
        # λ=0 geodesics reach the pole; the azimuthal 1/sin²θ terms must stay finite there
        for θp in (0.0, Float64(π))
            @test isfinite(θ_potential(met, ηtemp, 0.0, θp))
            @test all(isfinite, Krang.metric_uu(met, 5.0, θp))
            @test all(isfinite, Krang.p_bl_d(met, 5.0, θp, ηtemp, 0.0, true, false))
        end
        # off-pole behaviour unchanged (sanity)
        @test θ_potential(met, ηtemp, λtemp, π/4) ≈ ηtemp + met.spin^2*cos(π/4)^2 - λtemp^2*cot(π/4)^2
    end

    ssmet = Kerr(0.0)
    @test r_potential(ssmet, 27.0, 0.0, 5.0) ≈ 5.0 * (5.0 - 3.0) * (5.0 - 3.0) * (5.0 + 6.0)
    @test maximum(
        abs,
        Krang.get_radial_roots(ssmet, 27.0, 0.0) .-
        (-6.0 + 0im, 0.0 + 0im, 3.0 + 0im, 3.0 + 0im),
    ) ≈ 0.0 atol = 1e-5

    @testset "radial root ordering: real roots first ($T)" for T in (Float64, Float32)
        # the closed form yields this pair of real roots as (r1, r4); 256-bit reference roots
        roots = Krang.get_radial_roots(Kerr(T(0.9)), T(0.001), T(1.0))
        @test sum(Krang._isreal2, roots) == 2
        @test collect(real.(roots[1:2])) ≈ [-0.48923632103212117, 0.37090987361003536] rtol = 10eps(T)
        @test roots[3] ≈ conj(roots[4]) rtol = 100eps(T)
        @test real(roots[3]) ≈ 0.0591632237110429 rtol = 1e-3
        @test abs(imag(roots[3])) ≈ 0.031039380134137873 rtol = 1e-3
    end

    @testset "horizons r± = 1 ± √(1 − a²) to rounding ($T)" for T in (Float64, Float32)
        # r₋ is a²/r₊: the textbook 1 − √(1 − a²) cancels at small spin
        for a in (sqrt(eps(T)), 1e-3, 0.1, -0.9, 0.998, 0.99999)
            m, s = Kerr(T(a)), sqrt(1 - big(T(a))^2)
            @test horizon(m) ≈ 1 + s rtol = 2eps(T)
            @test inner_horizon(m) ≈ 1 - s rtol = 4eps(T)
        end
        @test inner_horizon(Kerr(zero(T))) === zero(T)
    end

    @testset "radial roots near the principal null direction (pole-on screen centre)" begin
        # R(r) = r⁴ + A r² + B r + C ≈ (r² + a²)² there; the roots must satisfy Vieta's relations
        # (Σr = 0, Σr_ir_j = A, Σr_ir_jr_k = −B, Πr = C) — an algorithm-independent check.
        for T in (Float64, Float32), a in (0.5, 0.9), (α, β) in ((1.4901161193847656e-8, 0.0), (1e-6, 0.0), (1e-5, 1e-5), (1e-3, 0.0), (0.0, 0.0))
            m = Krang.Kerr(T(a)); ηt, λt = η(m, T(α), T(β), zero(T)), λ(m, T(α), zero(T))
            A, B, C = a^2 - ηt - λt^2, 2 * (ηt + (λt - a)^2), -a^2 * ηt
            r = Complex{Float64}.(get_radial_roots(m, ηt, λt))
            @test all(isfinite, r)
            e2 = sum(r[i] * r[j] for i in 1:4 for j in i+1:4)
            e3 = sum(r[i] * r[j] * r[k] for i in 1:4 for j in i+1:4 for k in j+1:4)
            tol = T == Float64 ? 1e-12 : 1e-5
            @test abs(sum(r)) < tol && abs(e2 - A) < tol && abs(e3 + B) < tol && abs(prod(r) - C) < tol
        end
    end

    @testset "radial roots from the screen point near the principal null direction" begin
        # a = 0.94, θo = π/4, 1e-5 from the PND pixel (−a sinθo, 0); expected roots (sorted by imag) from a 512-bit computation
        args = (0.94f0, -0.66467035f0, 1.0f-5, 0.7853982f0)
        x = 7.381163797571832e-6
        expected = [x - 0.6646956085642113im, -x - 0.6646751463657427im, -x + 0.6646751463657427im, x + 0.6646956085642113im]
        for (T, rtol) in ((Float32, 1e-6), (Float64, 1e-14))
            a, α, β, θo = T.(args)
            r = sort(collect(Complex{Float64}.(get_radial_roots(Krang.Kerr(a), α, β, θo))), by = imag)
            @test maximum(abs, r .- expected) < rtol * maximum(abs, expected)
        end
        # screen centre, θo = 1°: ξ₀ just below the refinement switch; 512-bit reference
        x, y1, y2 = 0.006170298743179466, 0.49379103179185746, 0.5061328041853047
        r = get_radial_roots(Krang.Kerr(0.5), 0.0, 0.0, deg2rad(1.0))
        @test maximum(z -> minimum(abs, r .- z), (-x - y1 * im, -x + y1 * im, x - y2 * im, x + y2 * im)) < 1e-14
        # away from it: same roots as from η, λ
        for T in (Float32, Float64), (a, α, β, θo) in ((0.9, 5.0, 5.0, π / 4), (0.5, -3.0, 0.5, 1.2), (0.01, 0.2, -7.0, 0.1))
            m = Krang.Kerr(T(a))
            @test collect(get_radial_roots(m, T(α), T(β), T(θo))) ≈ collect(get_radial_roots(m, η(m, T(α), T(β), T(θo)), λ(m, T(α), T(θo)))) rtol = 10eps(T)
        end
    end

    @testset "Cardano branch without cancellation (Float32)" begin
        # −Q/2 + √(Δ/108) cancelled to 0 here (all roots NaN); 512-bit reference roots
        r = Krang.get_radial_roots(Krang.Kerr(0.998f0), -1.549091f0, 3.1984287f-6, 1.8946297f0)
        @test all(isfinite, r)
        @test collect(real.(r[1:2])) ≈ [-1.3798985109589308, 0.7746371575463731] rtol = 4eps(1f0)
        @test r[3] ≈ conj(r[4])
        @test real(r[3]) ≈ 0.30263067670627886 rtol = 4eps(1f0)
        @test abs(imag(r[3])) ≈ 0.20210489368406004 rtol = 4eps(1f0)
    end

    @testset "radial roots far from the hole (b up to 1e6)" begin
        # Outer pair ≈ ±b, inner pair → r₋, r₊. Float32 Ferrari overflowed (NaN) beyond b ≈ 2700 and lost the inner pair
        # (absolute error ~eps·b², misclassified as complex beyond b ≈ 7500); Float64 inner roots erred by 2e-8 at
        # b = 1.5e5. Reference: the same quartic (coefficients from the T-rounded screen point) in 256-bit BigFloat.
        for T in (Float32, Float64), b in (150, 1500, 5000, 15000, 150000, 1_500_000), (α, θo) in ((0, 0), (0.3b, 0.3), (0.9b, 1.5))
            m = Krang.Kerr(T(0.5))
            r = get_radial_roots(m, T(α), T(-b), T(θo))
            rB = setprecision(256) do
                get_radial_roots(Krang.Kerr(BigFloat(T(0.5))), BigFloat(T(α)), BigFloat(T(-b)), BigFloat(T(θo)))
            end
            @test sum(Krang._isreal2, r) == 4
            @test issorted(real.(r))
            @test maximum(i -> abs(real(r[i]) - real(rB[i])) / abs(real(rB[i])), 1:4) < 8eps(T)   # measured ≤ 1.8 eps
        end
    end

    @testset "case-2 Ip/Im and emission coordinates far from the hole (b up to 1.5e5)" begin
        # Far from the hole r3 − r₊ ~ 1/b², and the B-equation halves Ip_o, Ip_s ≈ τ/(r₊ − r3) cancelled to Ip ~ τ/r:
        # F32 Ip off by 0.56 (b = 1500) … 1e6 (b = 1.5e5) relative, F64 by 1.4 at b = 1.5e5; emission ϕ off by up to 2e-4
        # rad (F32) / 2e-11 (F64). `Case2PiMinusF` drops the halves. References in 256-bit BigFloat: Ip/Im at the same
        # T-rounded roots and rs (τ consistent with rs), emission coordinates from the same T-rounded screen point.
        Bf = BigFloat
        function old_Ipm(met, roots, rs, τ, νr)   # B-equations, for the gauge check
            _, _, r3, r4 = roots
            _, r31, r32, r41, r42, r43 = Krang._get_root_diffs(roots...)
            rp, rm = 1 + √(1 - met.spin^2), 1 - √(1 - met.spin^2)
            k = r32 * r41 / (r31 * r42)
            φo, φs = asin(√(r31 / r41)), asin(√abs((rs - r4) / (rs - r3) * r31 / r41))
            map((rp, rm)) do rh
                n, c = (rh - r3) * r41 / ((rh - r4) * r31), 2 / √(r31 * r42) * r43 / ((rh - r3) * (rh - r4))
                -c * Krang.JacobiElliptic.Pi(n, φo, k) - (τ / (rh - r3) + (νr ? -1 : 1) * c * Krang.JacobiElliptic.Pi(n, φs, k))
            end
        end
        for T in (Float32, Float64), b in (10, 150, 1500, 15000, 150000), (αf, θo) in ((0.3, 0.3), (0.0, 0.05), (0.9, 1.5))
            met = Krang.Kerr(T(0.5))
            pix = Krang.MinoTimePixel(Krang.WithEmissionTime(), met, T(αf * b), T(-b), T(θo))
            @test sum(Krang._isreal2, pix.roots) == 4
            pixB = setprecision(256) do
                Krang.MinoTimePixel(Krang.WithEmissionTime(), Krang.Kerr(Bf(T(0.5))), Bf(T(αf * b)), Bf(T(-b)), Bf(T(θo)))
            end
            for fr in (0.2, 0.45, 0.55, 0.8, 0.99)
                τ = T(fr) * pix.total_mino_time
                rs, νr, _, ok = Krang.emission_radius(pix, τ)
                @test ok
                _, _, Ip_s, Im_s = Krang.radial_w_I0_terms_integrals(met, rs, pix.roots, τ, νr)
                t, r, θ, ϕ, = Krang.emission_coordinates(pix, τ)
                setprecision(256) do
                    mB, rB, rsB = Krang.Kerr(Bf(T(0.5))), Bf.(real.(pix.roots)), Bf(rs)
                    τB = Krang.Ir_inf(mB, Complex{Bf}.(rB)) - Krang.Ir_s(mB, rsB, Complex{Bf}.(rB), νr)
                    IpmB = Krang.radial_inf_integrals_Ipm_case2(mB, rB) .- Krang.radial_w_I0_terms_integrals_case2(mB, rsB, rB, τB, νr)[3:4]
                    @test maximum(abs.((old_Ipm(mB, rB, rsB, τB, νr) .- IpmB) ./ IpmB)) < 1e-13   # same integrals as the B-equations
                    @test abs((pix.Ip_inf_m_I0_terms - Ip_s) / IpmB[1] - 1) < 20eps(T)                # measured ≤ 1.2e-6 / 3.0e-15
                    @test abs((pix.Im_inf_m_I0_terms - Im_s) / IpmB[2] - 1) < 20eps(T)
                    tB, rB_, θB, ϕB, = Krang.emission_coordinates(pixB, Bf(T(fr)) * pixB.total_mino_time)
                    @test abs(ϕ - ϕB) < 40eps(T)                                                     # measured ≤ 2.5e-6 / 4.1e-15
                    @test abs(θ - θB) < 80eps(T)
                    @test abs(r - rB_) / rB_ < 200eps(T)
                    @test abs(t - tB) / abs(tB) < 200eps(T)
                end
            end
        end
    end

    @testset "_isreal2 near-zero roots" begin
        # Schwarzschild r=0 root: ~3e-15 + 3e-15·i, must classify real.
        ηv = η(ssmet, 0.0, 50.0, π/3)
        λv = λ(ssmet, 0.0, π/3)
        roots = Krang.get_radial_roots(ssmet, ηv, λv)
        @test sum(Krang._isreal2, roots) == 4
        pix = Krang.SlowLightIntensityPixel(ssmet, 0.0, 50.0, π/3)
        @test isfinite(pix.I0_inf)
    end


    @testset "Radial Integrals 1" begin
        a = 0.99
        met = Krang.Kerr(a)
        @testset "Case 2" begin
            α = 10.0
            β = 10.0
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]
                ηcase1 = η(met, α, β, θo)
                λcase1 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase1, λcase1)
                _, _, _, root = roots
                @test sum(Krang._isreal2.(roots)) == 4

                rs = 1.1 * real(root)
                τ1 = Ir(pix, true, rs)[1]
                τf = total_mino_time(met, roots)
                I0, I1, I2, Ip, Im = Krang.radial_integrals(pix, rs, τ1, true)
                @testset "I0/Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase1, λcase1, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τ1 / sol.u ≈ 1.0 atol = 1e-5

                    prob = IntegralProblem(f, (real(root), Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τf / (2sol.u) ≈ 1.0 atol = 1e-5
                end
                @testset "I1" begin
                    f1(r, p) = r * inv(√(r_potential(met, ηcase1, λcase1, r)))
                    prob1 = IntegralProblem(f1, (rs, 1e6))
                    sol1 = solve(prob1, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test I1 / (sol1.u - log(1e6)) ≈ 1.0 atol = 1e-5
                end

                @testset "I2" begin
                    #Regularized Time            
                    f2(r, p) = r^2 * inv(√(r_potential(met, ηcase1, λcase1, r)))
                    prob2 = IntegralProblem(f2, (rs, 1e6))
                    sol2 = solve(prob2, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test I2 / (sol2.u - 1e6) ≈ 1.0 atol = 1e-3
                end
            end
        end

        @testset "Case 3" begin
            α = 1.0
            β = 3.0
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                ηcase3 = η(met, α, β, θo)
                λcase3 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase3, λcase3)
                @test sum(Krang._isreal2.(roots)) == 2
                rs = 1.1horizon(met)
                rh = horizon(met)
                τ3 = Ir(pix, true, rs)[1]
                τf = total_mino_time(met, roots)
                I0, I1, I2, Ip, Im = Krang.radial_integrals(pix, rs, τ3, true)
                @testset "I0/Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase3, λcase3, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-5, abstol = 1e-5)
                    @test τ3 / sol.u ≈ 1.0 atol = 1e-5

                    prob = IntegralProblem(f, (rh, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-5, abstol = 1e-5)
                    @test τf / sol.u ≈ 1.0 atol = 1e-5
                end
                @testset "I1" begin
                    f1(r, p) = r * inv(√(r_potential(met, ηcase3, λcase3, r)))
                    prob1 = IntegralProblem(f1, (rs, 1e6))
                    sol1 = solve(prob1, HCubatureJL(); reltol = 1e-8, abstol = 1e-8)
                    @test I1 / (sol1.u - log(1e6)) ≈ 1.0 atol = 1e-5
                end
                @testset "I2" begin
                    #Regularized Time            
                    f2(r, p) = r^2 * inv(√(r_potential(met, ηcase3, λcase3, r)))
                    prob2 = IntegralProblem(f2, (rs, 1e6))
                    sol2 = solve(prob2, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test I2 / (sol2.u - 1e6) ≈ 1.0 atol = 1e-5
                end
            end
        end
        @testset "Case 4" begin
            α = 0.1
            β = 0.1
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                ηcase4 = η(met, α, β, θo)
                λcase4 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase4, λcase4)
                @test sum(Krang._isreal2.(roots)) == 0
                rs = horizon(met)
                rh = horizon(met)
                τ4 = Ir(pix, true, rs)[1]
                τf = total_mino_time(met, roots)
                I0, I1, I2, Ip, Im = Krang.radial_integrals(pix, rs, τ4, true)
                @testset "I0/Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase4, λcase4, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τ4 / sol.u ≈ 1.0 atol = 1e-5

                    prob = IntegralProblem(f, (rh, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τf / sol.u ≈ 1.0 atol = 1e-5
                end
                @testset "I1" begin
                    f1(r, p) = r * inv(√(r_potential(met, ηcase4, λcase4, r)))
                    prob1 = IntegralProblem(f1, (rs, 1e10))
                    sol1 = solve(prob1, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test I1 / (sol1.u - log(1e10)) ≈ 1.0 atol = 1e-5
                end
                @testset "I2" begin
                    #Regularized Time            
                    f2(r, p) = r^2 * inv(√(r_potential(met, ηcase4, λcase4, r)))
                    prob2 = IntegralProblem(f2, (rs, 1e6))
                    sol2 = solve(prob2, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test I2 / (sol2.u - 1e6) ≈ 1.0 atol = 1e-5
                end
            end
        end
    end
    @testset "S1: quadrature of the integrand; Float32 at tanφ = 1/α and for a nearly real complex root pair" begin
        x, w = gausslegendre(400)
        quad(α, φ, j) = φ / 2 * sum(w .* map(θ -> inv((1 + α * tan(θ)) * √(1 - j * sin(θ)^2)), φ / 2 .* (x .+ 1)))
        for (α, φ, j) in ((0.3, 1.2, 0.6), (-0.002, 1.55, 0.9), (-0.002, 1.56, 0.97), (0.002, 1.5, 0.97),
                          (2.0, -0.3, 0.2), (-0.5, -1.2, 0.8), (0.05, 1.5, 0.999), (0.0, 1.3, 0.7))
            @test Krang.S1(α, φ, j) ≈ quad(α, φ, j) rtol = 1e-12
        end
        # tanφ = +1/α: the integrand is regular
        for α in (-0.002f0, 0.002f0, -0.05f0), j in (0.9f0, 0.9996f0), δ in (-3f-3, -1f-4, 2f-5, 1f-3)
            φ = atan(inv(abs(α))) * sign(α) + δ
            @test Krang.S1(α, φ, j) ≈ Krang.S1(Float64(α), Float64(φ), Float64(j)) atol = 2f-4
        end
        # case 4, complex root pair with |Im r| = 0.0104: every sample has φ within 4e-3 of π/2, horizon α ~ −1e-3
        p32 = Krang.SlowLightIntensityPixel(Kerr(0.94f0), -0.9375f0, 0f0, Float32(π / 3))
        p64 = Krang.SlowLightIntensityPixel(Kerr(Float64(0.94f0)), -0.9375, 0.0, Float64(Float32(π / 3)))
        τt = Krang.total_mino_time(p64)
        for f in range(0.02, 0.98, length = 97)
            ϕ32 = Krang.emission_coordinates(p32, Float32(f * τt))[4]
            ϕ64 = Krang.emission_coordinates(p64, Float64(Float32(f * τt)))[4]
            @test rem2pi(ϕ32 - ϕ64, RoundNearest) ≈ 0 atol = 1e-2
        end
    end

    @testset "Case 3 F32 stability (αp/αm cancellation)" begin
        # F32 photon-ring grazing pixel; (S,D,R)-form keeps case-3 fields F32-close to F64.
        p64 = Krang.SlowLightIntensityPixel(Krang.Kerr(0.94), -2.6, 0.6, π / 3)
        p32 =
            Krang.SlowLightIntensityPixel(Krang.Kerr(0.94f0), -2.6f0, 0.6f0, Float32(π / 3))
        @test p32.Ip_inf_m_I0_terms ≈ p64.Ip_inf_m_I0_terms rtol = 1e-2
        @test p32.Im_inf_m_I0_terms ≈ p64.Im_inf_m_I0_terms rtol = 1e-2
        @test p32.Iϕ_inf ≈ p64.Iϕ_inf rtol = 1e-2
        @test p32.It_inf ≈ p64.It_inf rtol = 1e-2
    end
    @testset "Case 3 _R1_alpha_combined: R≤0 removable-singularity limit" begin
        # _R1_alpha_combined = 2·r21·√AB·(S·f1 − D·Π)/R is a 0/0 as R = 4·A·B·r1·r2 → 0
        # (n_α = S²/R → ∞ ⇒ Pi(Inf)=NaN). For R ≤ 0 it must take the closed-form L'Hôpital limit.
        f(r2) = Krang._R1_alpha_combined(2.0, 3.0, 1.0, r2, 5.0, 1.0, 0.5)
        lim = f(0.0)
        @test isfinite(lim)                       # R = 0 exactly → limit (was NaN: Pi(Inf))
        @test isfinite(f(-1e-5))                  # R < 0 → limit
        @test isfinite(f(-1e-3))
        # Seamless branch: the singular form (R > 0) converges to the R = 0 limit at O(R).
        @test isapprox(f(1e-6), lim; rtol = 1e-3)
        @test isapprox(f(1e-5), lim; rtol = 1e-2)
        # Float32 at exactly R = 0 (the regime where the bug bites) is finite.
        @test isfinite(Krang._R1_alpha_combined(2.0f0, 3.0f0, 1.0f0, 0.0f0, 5.0f0, 1.0f0, 0.5f0))
    end
    @testset "Case 3 _case3_R1_product: removable singularity at cosφ = D/S" begin
        # S·f1 and D·Π(n > 1) each have a log pole at cosφ = D/S that cancels in C1. Evaluated apart, the error grew as
        # eps/|cosφ − D/S| (F32: O(1) within a few ulp; F64: Inf at the point, atanh(±1)). Inputs: a = 0.94, pole-on
        # pixel (α, β) = (2, −0.5) at θo = 0.5°, both horizon roots (r1, r2 measured from r±); the αp point lies inside
        # that ray's φ range. References: 2·r21·√AB·PV∫₀^φ dθ/((D + S·cosθ)·√(1 − j·sin²θ)) by 256-bit QuadGK (pole
        # subtracted analytically) at φ = acos(big(cosφ)), cosφ = D/S ± k ulp, k ∈ (-64, -8, -2, -1, 0, 1, 2, 8, 64).
        # Error is measured against S (the scale of S·f1 and D·Π): the αp C1 is itself a ~1 % residue of them.
        ks = (-64, -8, -2, -1, 0, 1, 2, 8, 64)
        nudge(x, k) = k ≥ 0 ? foldl((y, _) -> nextfloat(y), 1:k; init = x) : foldl((y, _) -> prevfloat(y), 1:-k; init = x)
        function C1_at(A, B, r1, r2, r21, j, k)
            c = Krang.Case3R1Product(A, B, r1, r2, r21, j)
            T = typeof(A)
            cosφ = nudge(c.D / c.S, k)
            φ = acos(cosφ)
            sinφ = √(one(T) - cosφ * cosφ)
            FmΠn1 = Krang.JacobiElliptic.F(φ, j) - Krang.JacobiElliptic.Pi(c.n1, φ, j)
            return Krang._case3_R1_product(c, sinφ, cosφ, √(one(T) - j * sinφ * sinφ), FmΠn1), c.S
        end
        cases = (
            (Float32, 1e-6, (A = 1.5263046f0, B = 3.8305192f0, r21 = 2.9081898f0, j = 0.86538357f0), (
                ((3.856348f0, 0.948158f0), (-0.11323402158134285, -0.11322776048192694, -0.1132270896489234,
                    -0.11322697784340544, -0.11322686603788251, -0.11322675423235462, -0.11322664242682177,
                    -0.11322597159352041, -0.11321971047409059)),
                ((3.1739988f0, 0.26580906f0), (-5.539588000110879, -5.539576587008669, -5.539575364174591,
                    -5.539575160368879, -5.5395749565631585, -5.539574752757429, -5.53957454895169,
                    -5.539573326117065, -5.539561912978047)))),
            (Float64, 5e-15, (A = 1.526304951881864, B = 3.8305191274448536, r21 = 2.908189570624993, j = 0.8653834813600276), (
                ((3.8563477507353165, 0.9481581801103234), (-0.11322517861913353, -0.11322517861912187,
                    -0.11322517861912063, -0.11322517861912042, -0.11322517861912021, -0.11322517861912,
                    -0.11322517861911979, -0.11322517861911854, -0.11322517861910687)),
                ((3.1739988663660372, 0.26580929574104406), (-5.539570027044953, -5.539570027044932,
                    -5.53957002704493, -5.539570027044929, -5.539570027044929, -5.539570027044929,
                    -5.539570027044928, -5.539570027044927, -5.539570027044905)))),
        )
        for (T, tol, (; A, B, r21, j), roots) in cases, ((r1, r2), refs) in roots, (k, ref) in zip(ks, refs)
            v, S = C1_at(A, B, r1, r2, r21, j, k)
            @test v isa T
            @test isfinite(v)
            @test abs(v - ref) ≤ tol * S
        end
        # _R1_alpha_combined (the same product with F − Π(n1) from φ) at generic φ, F64, same reference
        A, B, r21, j = 1.526304951881864, 3.8305191274448536, 2.908189570624993, 0.8653834813600276
        for ((r1, r2), refs) in (((3.8563477507353165, 0.9481581801103234), (0.6005730044174139, 3.2015495180936524, -2.4920586237228686)),
                                 ((3.1739988663660372, 0.26580929574104406), (2.198241352944491, 7.625552097103054, -6.03207935505157))),
            (φ, ref) in zip((0.3, 1.0, 2.5), refs)
            @test Krang._R1_alpha_combined(A, B, r1, r2, r21, φ, j) ≈ ref rtol = 2e-15
        end
    end
    @testset "Float32 case-3 degenerate pixels: finite inf integrals" begin
        # Screen points (spin, θo, α, β) of three F32 SynchrayGR pixels that rendered 0 before the case-3 fixes.
        # Computed once with SynchrayGR 88a54f4 `_pixel_geometry` (CameraOrtho, BH at the origin, rg = 1) from
        # (viewing angle, spin, screen uv): (40°, 0.0999, (−5.126582, −0.18987341)), (15°, 0.0999,
        # (−4.1489363, −0.31914893)), (30°, 0.027813217461255084, (−1.7872341, −4.8510637)).
        # 1, 2: R_m = 4·A·B·r1·r2 at the F32 underflow boundary (R ≤ 0 removable singularity, Im_∞ was NaN);
        # 3: photon-sphere separatrix, F32 rounds k_r above 1 (total Mino time was negative, inf integrals NaN).
        for (a, θo, α, β) in ((0.0999f0, 0.6981315f0, -0.18987344f0, 5.1265826f0),
                              (0.0999f0, 0.26179898f0, -0.31914896f0, 4.1489367f0),
                              (0.027813217f0, 0.5235988f0, -4.8510637f0, 1.7872341f0))
            met = Krang.Kerr(a)
            roots = Krang.get_radial_roots(met, α, β, θo)
            λ = Krang.λ(met, α, θo)
            @test count(Krang._isreal2, roots) == 2
            @test all(isfinite, Krang.radial_inf_integrals_Ipm_case3(met, roots))
            @test all(isfinite, Krang.radial_inf_integrals_case3(met, roots))
            @test Krang.total_mino_time(met, roots) > 0
            @test isfinite(Krang.Iϕ_inf_case3(met, roots, λ))
            @test isfinite(Krang.It_inf_case3(met, roots, λ))
        end
    end
    @testset "θ-potential up = Δθ+√(Δθ²+η/a²): F32 catastrophic cancellation (Δθ<0)" begin
        # Near-equatorial geodesic at low spin: |Δθ| ≫ √(η/a²), so the upper root up = Δθ + disc
        # catastrophically cancels. In F32 up rounds to exactly 0 ⇒ k = up/um = 0, tempfac ∝ up = 0,
        # so the Gt constants are 0/0 = NaN and the Gϕ/Gθ constants collapse to wrong values.
        # _θ_roots takes the non-cancelling root directly and the other from u₊u₋ = −η/a².
        # (a² = 1, η = 7, λ² = 2e6 − 6 ⇒ Δθ = −1e6; u₊ = √(1e12 + 7) − 1e6, u₋ = −√(1e12 + 7) − 1e6)
        r = Krang._θ_roots(1.0f0, 7.0f0, sqrt(2.0f6 - 6), 0.0f0)
        @test [r.up, r.um_a2, r.one_m_up] ≈ [3.4999999999938749e-6, -2.0000000000035e6, 0.9999965000000000] rtol = 1e-5
        # λ = 0 (pole passage): 1 − u₊ = 0 and u₋ = −η/a², also for vortical η < 0
        r = Krang._θ_roots(0.81f0, -0.2f0, 0.0f0, 0.5f0)
        @test r.one_m_up == 0 && r.up ≈ 1 && r.um_a2 ≈ 0.2f0
        # spin 0: u₊ = η/(η + λ²), a²u₋ = −(η + λ²), finite (η/a² → ∞ in the unscaled roots)
        r = Krang._θ_roots(0.0, 3.0, 2.0, 0.25)
        @test [r.up, r.um_a2, r.one_m_up] ≈ [3 / 7, -7.0, 4 / 7] rtol = 1e-14
        # anchored at the observer (pixels): same roots; at β = 0 the observer is exactly at a turning point
        for (a, α, β, θo) in ((0.9, -0.8, 0.0, 2π / 3), (0.9, 3.0, 0.0, π / 5), (0.9, -0.8, 0.3, 2π / 3), (0.0, 1.0, 2.0, 1.0))
            met = Kerr(a)
            ro = Krang._θ_roots_observer(met, θo, α, β, Krang.λ(met, α, θo))
            re = Krang._θ_roots(a^2, Krang.η(met, α, β, θo), Krang.λ(met, α, θo), cos(θo)^2)
            @test [ro.up, ro.um_a2, ro.one_m_up, ro.D] ≈ [re.up, re.um_a2, re.one_m_up, re.D] rtol = 1e-12
            iszero(β) && @test(iszero(ro.d_up) || iszero(ro.ad_um))
        end
        # End-to-end on a real pixel (spin 0.01, edge-on-ish): the F32 SlowLightIntensityPixel
        # θ-constants must match F64 (RED before fix: up=0 ⇒ Gϕ/Gθ wrong, Gt NaN).
        a = 0.01f0; α = -15.0f0; β = 3.5106387f0; θo = Float32(deg2rad(100))
        p32 = Krang.SlowLightIntensityPixel(Kerr(a), α, β, θo)
        p64 = Krang.SlowLightIntensityPixel(Kerr(Float64(a)), Float64(α), Float64(β), Float64(θo))
        @test p32.absGϕo_Gϕhat[1] ≈ p64.absGϕo_Gϕhat[1] rtol = 1e-2
        @test p32.absGϕo_Gϕhat[2] ≈ p64.absGϕo_Gϕhat[2] rtol = 1e-2
        @test p32.absGθo_Gθhat[1] ≈ p64.absGθo_Gθhat[1] rtol = 1e-2
        @test p32.absGθo_Gθhat[2] ≈ p64.absGθo_Gθhat[2] rtol = 1e-2
        # Gt-hat must be finite (RED: NaN from 0/0). Its value-correctness is the Carlson-R_D cycle.
        @test all(isfinite, p32.absGto_Gthat)
    end
    @testset "θ constants at spin 0 (Schwarzschild: cosθ = cosθ₊·sin(√(η+λ²)·τ + w₀))" begin
        # α = 0, β = 50, θo = π/3: λ = 0, η = 2500, w₀ = π/6; NaN here (η/a² = ∞) used to hang the Carlson loops
        p = Krang.SlowLightIntensityPixel(Kerr(0.0), 0.0, 50.0, π / 3)
        @test collect(p.absGθo_Gθhat) ≈ [π / 300, π / 50] rtol = 1e-14
        @test collect(p.absGto_Gthat) ≈ [(π / 12 - sin(π / 3) / 4) / 50, π / 100] rtol = 1e-12
    end
    @testset "near-pole F32 θ constants (θo = 0.5°, vortical centre pixel)" begin
        # a² + η = a²sin²θo + α²cos²θo + β² ≪ a² and 1 − u₋ ≪ 1: formed from η (or from cosθo) they cancel in F32;
        # u₊ − u₋ collapsed and the Carlson R_F/R_J got +Inf (returning 0): Go_ϕ was 0.0 instead of 1702.6.
        a, α, β, θo = 0.94f0, 1.0f-3, 1.0f-3, Float32(deg2rad(0.5))
        p32 = Krang.SlowLightIntensityPixel(Kerr(a), α, β, θo)
        p64 = Krang.SlowLightIntensityPixel(Kerr(Float64(a)), Float64(α), Float64(β), Float64(θo))
        for f in (:absGθo_Gθhat, :absGϕo_Gϕhat, :absGto_Gthat)
            @test collect(getfield(p32, f)) ≈ collect(getfield(p64, f)) rtol = 1e-5
        end
    end
    @testset "Radial inversion _rs_case3: F32 large-r cn accuracy near unit modulus" begin
        # At large emission radius (small Mino time) the case-3 inversion rs = num/den evaluates
        # cn(X3, k) at a moderate argument (X3≈10.9) with near-unity modulus (k≈0.9999); an error of
        # ~0.014 in cn is amplified ~3× by the small den = −A+B+(A+B)cn (rs ≈ 320 vs the true ≈100).
        p64 = Krang.SlowLightIntensityPixel(Kerr(0.7), -1.6, 4.3658, π / 4)
        p32 = Krang.SlowLightIntensityPixel(Kerr(0.7f0), -1.6f0, 4.3658f0, Float32(π / 4))
        rh64 = 1 + sqrt(1 - 0.7^2)
        r64 = Krang._rs_case3(p64, rh64, 0.01)[1]
        r32 = Krang._rs_case3(p32, Float32(rh64), 0.01f0)[1]
        @test r32 ≈ r64 rtol = 1e-2        # RED: 320 vs 100
        @test Krang.JacobiElliptic.cn(10.879791f0, 0.99991f0) ≈ -0.548261 rtol = 1e-3  # F64 oracle
    end
    @testset "Radial Integrals 2" begin
        a = 0.99
        met = Krang.Kerr(a)
        @testset "Case 2" begin
            α = 10.0
            β = 10.0
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                ηcase1 = η(met, α, β, θo)
                λcase1 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase1, λcase1)
                _, _, _, root = roots
                @test sum(Krang._isreal2.(roots)) == 4

                rs = 1.1 * real(root)
                τ1 = Ir(pix, true, rs)[1]
                @testset "Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase1, λcase1, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τ1 / sol.u ≈ 1.0 atol = 1e-5
                end

                @testset "Iϕ" begin
                    fϕ(r, p) =
                        a *
                        (2r - a * λcase1) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase1, λcase1, r)))
                    probϕ = IntegralProblem(fϕ, (rs, Inf))
                    solϕ = solve(probϕ, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    Iϕ = Krang.Iϕ(pix, rs, τ1, true)
                    @test Iϕ / solϕ.u ≈ 1.0 atol = 1e-5
                end

                @testset "It" begin
                    #Regularized Time            
                    ft(r, p) = -(
                        (r^2 * (r^2 - 2r + a^2) + 2r * (r^2 + a^2 - a * λcase1)) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase1, λcase1, r)))
                    )

                    probt = IntegralProblem(ft, (rs, 1e6))
                    solt = solve(probt, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    It = Krang.It(pix, rs, τ1, true)
                    @test It / (solt.u + 1e6 + 2log(1e6)) ≈ 1.0 atol = 1e-3
                end
            end
        end

        @testset "Case 3" begin
            α = 1.0
            β = 3.0
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                ηcase3 = η(met, α, β, θo)
                λcase3 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase3, λcase3)
                @test sum(Krang._isreal2.(roots)) == 2
                rs = 1.1horizon(met)
                τ3 = Ir(pix, true, rs)[1]
                @testset "Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase3, λcase3, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-5, abstol = 1e-5)
                    @test τ3 / sol.u ≈ 1.0 atol = 1e-5
                end
                @testset "Iϕ" begin
                    fϕ(r, p) =
                        a *
                        (2r - a * λcase3) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase3, λcase3, r)))
                    probϕ = IntegralProblem(fϕ, (rs, Inf))
                    solϕ = solve(probϕ, HCubatureJL(); reltol = 1e-8, abstol = 1e-8)
                    Iϕ = Krang.Iϕ(pix, rs, τ3, true)
                    @test Iϕ / (solϕ.u) ≈ 1.0 atol = 1e-5
                end
                @testset "It" begin
                    #Regularized Time            
                    ft(r, p) = -(
                        (r^2 * (r^2 - 2r + a^2) + 2r * (r^2 + a^2 - a * λcase3)) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase3, λcase3, r)))
                    )
                    probt = IntegralProblem(ft, (rs, 1e6))
                    solt = solve(probt, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    It = Krang.It(pix, rs, τ3, true)
                    #@test It ≈ solt.u + 1e6 + 2log(1e6) atol = 1e-3
                    @test It / (solt.u + 1e6 + 2log(1e6)) ≈ 1.0 atol = 1e-3

                end
            end
        end
        @testset "Case 4" begin
            α = 0.05
            β = 0.1
            θo = π / 4
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                ηcase4 = η(met, α, β, θo)
                λcase4 = λ(met, α, θo)
                roots = get_radial_roots(met, ηcase4, λcase4)
                @test sum(Krang._isreal2.(roots)) == 0
                rs = 1.1horizon(met)
                τ4 = Ir(pix, true, rs)[1]
                @testset "Ir" begin
                    f(r, p) = inv(√(r_potential(met, ηcase4, λcase4, r)))
                    prob = IntegralProblem(f, (rs, Inf))
                    sol = solve(prob, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    @test τ4 / sol.u ≈ 1.0 atol = 1e-5
                end
                @testset "Iϕ" begin
                    fϕ(r, p) =
                        a *
                        (2r - a * λcase4) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase4, λcase4, r)))
                    probϕ = IntegralProblem(fϕ, (rs, Inf))
                    solϕ = solve(probϕ, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    Iϕ = Krang.Iϕ(pix, rs, τ4, true)
                    @test Iϕ / solϕ.u ≈ 1.0 atol = 1e-5
                end
                @testset "It" begin
                    #Regularized Time
                    ft(r, p) = -(
                        (r^2 * (r^2 - 2r + a^2) + 2r * (r^2 + a^2 - a * λcase4)) *
                        inv((r^2 - 2r + a^2) * √(r_potential(met, ηcase4, λcase4, r)))
                    )
                    probt = IntegralProblem(ft, (rs, 1e6))
                    solt = solve(probt, HCubatureJL(); reltol = 1e-10, abstol = 1e-10)
                    It = Krang.It(pix, rs, τ4, true)

                    @test It / (solt.u + 1e6 + 2log(1e6)) ≈ 1.0 atol = 1e-3
                end
                @testset "radial_inf_integrals_case4 Im" begin
                    # direct Im check vs adaptive numerical integration
                    rp = 1 + √(1 - a^2);
                    rm = 1 - √(1 - a^2)
                    _, _, _, Im_anal = Krang.radial_inf_integrals_case4(met, roots)
                    _, _, _, Im_s =
                        Krang.radial_w_I0_terms_integrals_case4(met, rs, roots, τ4)
                    Im_full_anal = Im_anal - Im_s
                    fIm(r, p) = inv((r - rm) * √(Krang.r_potential(met, ηcase4, λcase4, r)))
                    sol_Im = solve(
                        IntegralProblem(fIm, (rs, Inf)),
                        HCubatureJL();
                        reltol = 1e-10,
                        abstol = 1e-10,
                    )
                    @test Im_full_anal / sol_Im.u ≈ 1.0 atol = 1e-4
                end
            end
        end
    end
    @testset "Inclination Integrals" begin
        a = 0.99
        met = Krang.Kerr(a)
        @testset "θo:$θo" for θo in [π / 4, 3π / 4]
            @testset "Ordinary Geodesics" begin
                α = 10.0
                @testset "isindir: $isindir" for isindir in [true, false]
                    β = isindir ? 10.0 : -10.0
                    β *= sign(cos(θo))

                    @testset "$pixtype" for (pixtype, pix) in [
                        ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                        (
                            "Cached Slow Light Intensity Pixel",
                            Krang.SlowLightIntensityPixel(met, α, β, θo),
                        ),
                    ]


                        tempη = η(met, α, β, θo)
                        tempλ = λ(met, α, θo)
                        a2 = met.spin^2
                        Δθ = (1.0 - (tempη + tempλ^2) / a2) / 2
                        Δθ2 = Δθ^2
                        desc = √(Δθ2 + tempη / a2)
                        up = Δθ + desc

                        θturning = acos(√up) * (1 + 1e-10)
                        @testset "Gθ" begin
                            @testset "θs:$θs" for θs in clamp.(
                                (1, 3) .* (acos(-√up) - acos(√up)) ./ 4 .+ acos(√up),
                                0.0,
                                π,
                            )
                                fθ(θ, p) = inv(√(Krang.θ_potential(met, tempη, tempλ, θ)))
                                probts = IntegralProblem(fθ, (θs, π / 2))
                                solθs = solve(
                                    probts,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probto = IntegralProblem(fθ, (θo, π / 2))
                                solθo = solve(
                                    probto,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probt = IntegralProblem(fθ, (θturning, π / 2))
                                solθt = solve(
                                    probt,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )

                                τ = 0
                                if isindir
                                    τ = 2solθt.u - abs(solθo.u + solθs.u)
                                else
                                    τ = abs(solθo.u - solθs.u)
                                end
                                tempGθ, tempGs, tempGo, tempGhat, _ =
                                    Krang.Gθ(pix, θs, isindir, 0)

                                @test tempGθ / τ ≈ 1.0 atol = 1e-3
                                @test tempGs / solθs.u ≈ 1.0 atol = 1e-3
                                @test tempGo / solθo.u ≈ 1.0 atol = 1e-3
                                @test tempGhat / (2solθt.u) ≈ 1.0 atol = 1e-3

                                @test Krang.Gs(pix, τ) / tempGs ≈ 1.0 atol = 1e-3
                            end
                        end
                        @testset "Gϕ" begin
                            @testset "θs:$θs" for θs in clamp.(
                                (1, 3) .* (acos(-√up) - acos(√up)) ./ 4 .+ acos(√up),
                                0.0,
                                π,
                            )
                                fθ(θ, p) =
                                    csc(θ)^2 *
                                    inv(√(Krang.θ_potential(met, tempη, tempλ, θ)))
                                probts = IntegralProblem(fθ, (θs, π / 2))
                                solθs = solve(
                                    probts,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probto = IntegralProblem(fθ, (θo, π / 2))
                                solθo = solve(
                                    probto,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probt = IntegralProblem(fθ, (θturning, π / 2))
                                solθt = solve(
                                    probt,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )

                                τ = 0
                                if isindir
                                    τ = 2solθt.u - abs(solθo.u + solθs.u)
                                else
                                    τ = abs(solθo.u - solθs.u)
                                end
                                tempGϕ, tempGs, tempGo, tempGhat, _ =
                                    Krang.Gϕ(pix, θs, isindir, 0)

                                @test tempGϕ / τ ≈ 1.0 atol = 1e-3
                                @test tempGs / solθs.u ≈ 1.0 atol = 1e-3
                                @test tempGo / solθo.u ≈ 1.0 atol = 1e-3
                                @test tempGhat / (2solθt.u) ≈ 1.0 atol = 1e-3

                            end
                        end
                        @testset "Gt" begin
                            @testset "θs:$θs" for θs in clamp.(
                                (1, 3) .* (acos(-√up) - acos(√up)) ./ 4 .+ acos(√up),
                                0.0,
                                π,
                            )
                                ft(θ, p) =
                                    cos(θ)^2 *
                                    inv(√(Krang.θ_potential(met, tempη, tempλ, θ)))
                                probts = IntegralProblem(ft, (θs, π / 2))
                                solθs = solve(
                                    probts,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probto = IntegralProblem(ft, (θo, π / 2))
                                solθo = solve(
                                    probto,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )
                                probt = IntegralProblem(ft, (θturning, π / 2))
                                solθt = solve(
                                    probt,
                                    HCubatureJL();
                                    reltol = 1e-12,
                                    abstol = 1e-12,
                                )

                                τ = 0
                                if isindir
                                    τ = 2solθt.u - abs(solθo.u + solθs.u)
                                else
                                    τ = abs(solθo.u - solθs.u)
                                end

                                tempGt, tempGs, tempGo, tempGhat, _ =
                                    Krang.Gt(pix, θs, isindir, 0)

                                @test tempGt / τ ≈ 1.0 atol = 1e-3
                                @test tempGs / solθs.u ≈ 1.0 atol = 1e-3
                                @test tempGo / solθo.u ≈ 1.0 atol = 1e-3
                                @test tempGhat / (2solθt.u) ≈ 1.0 atol = 1e-3
                            end
                        end
                    end
                end
            end
        end
    end
    @testset "Tetrad transformation" begin
        metric = Kerr(0.99)
        rs = 4.0
        θs = π / 3
        jacbz_d_u = jac_bl_d_zamo_u(metric, rs, θs)
        jacbz_u_d = jac_bl_u_zamo_d(metric, rs, θs)
        jaczb_d_u = jac_zamo_d_bl_u(metric, rs, θs)
        jaczb_u_d = jac_zamo_u_bl_d(metric, rs, θs)
        jacfz_u_d = jac_fluid_u_zamo_d(metric, 0.5, π / 4, π / 4)
        jaczf_u_d = jac_fluid_u_zamo_d(metric, -0.5, π / 4, π / 4)
        trivjacfz_u_d = jac_fluid_u_zamo_d(metric, 0.0, 0.0, 0.0)
        met_uu = metric_uu(metric, rs, θs)
        met_dd = metric_dd(metric, rs, θs)
        minkowski = [-1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
        identity = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]

        @test maximum(abs, trivjacfz_u_d .- identity) ≈ 0 atol = 1e-10
        @testset "Inversion" begin
            @test maximum(abs, (jacbz_u_d * jaczb_u_d) .- identity) ≈ 0 atol = 1e-10
            @test maximum(abs, (jacbz_d_u * jaczb_d_u) .- identity) ≈ 0 atol = 1e-10
            @test maximum(abs, (jacfz_u_d * jaczf_u_d) .- identity) ≈ 0 atol = 1e-10
        end

        # Check that the local metric is Minkowski in the ZAMO basis.
        @testset "Metric transformation" begin
            @test maximum(abs, (jaczb_u_d * met_uu * jaczb_u_d') .- minkowski) ≈ 0 atol =
                1e-10
            @test maximum(abs, (jaczb_d_u * met_dd * jaczb_d_u') .- minkowski) ≈ 0 atol =
                1e-10
        end
    end
end
