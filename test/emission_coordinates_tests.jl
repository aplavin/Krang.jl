@testset "Ray tracer Functions" begin

    @testset "Emission radius" begin
        a = 0.99
        met = Krang.Kerr(a)
        α = 10.0
        β = 1.0
        θo = π / 2
        @testset "$pixtype" for (pixtype, pix) in [
            ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
            (
                "Cached Slow Light Intensity Pixel",
                Krang.SlowLightIntensityPixel(met, α, β, θo),
            ),
        ]

            @test !emission_radius(pix, π / 2, true, 2)[5]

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
                    @test Krang.emission_radius(pix, τ1)[1] / rs ≈ 1 atol = 1e-5
                end
            end

            @testset "Case 3" begin
                α = 1.0
                β = 1.0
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
                    @test Krang.emission_radius(pix, τ3)[1] / rs ≈ 1 atol = 1e-5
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
                    rs = 1.1horizon(met)
                    τ4 = Ir(pix, true, rs)[1]
                    @test Krang.emission_radius(pix, τ4)[1] / rs ≈ 1 atol = 1e-5
                end
            end
        end
    end
    @testset "Emission inclination" begin
        # Make sure Emission inclination is the inverse of Gθ
        function coordinate_point(
            pix::Krang.AbstractPixel,
            geometry::Krang.ConeGeometry{T,A},
        ) where {T,A}
            n, rmin, rmax = geometry.attributes
            θs = geometry.opening_angle

            coords = ntuple(j -> zero(T), Val(4))

            isindir = false
            for _ = 1:2
                isindir ⊻= true
                ts, rs, ϕs = emission_coordinates(pix, geometry.opening_angle, isindir, n)
                if rs ≤ rmin || rs ≥ rmax
                    continue
                end
                coords = isnan(rs) ? observation : (ts, rs, θs, ϕs)
            end
            return coords
        end

        @testset "a=$a" for a in [0.99, 0.5, 0.01, -0.01, -0.5, -0.99]
            met = Krang.Kerr(a)
            @testset "$pixtype" for (pixtype, fcam) in [
                ("Intensity Pixel", Krang.IntensityCamera),
                ("Slow Light Intensity Pixel", Krang.SlowLightIntensityCamera),
            ]
                @testset "θs:$θs" for θs in
                                      [π / 5, π / 4, π / 3, π / 2, 2π / 3, 3π / 4, 4π / 5]
                    θo = π/4.1;
                    ρmax = 7.0;
                    sze = 400;
                    rmax = 1000.0; # maximum radius to be ray traced

                    pixels = Vector{Krang.AbstractPixel}(undef, 3)

                    cam = fcam(met, θo, -ρmax, ρmax, -ρmax, ρmax, sze);
                    geometries =
                        (Krang.ConeGeometry(θs, (i, Krang.horizon(met), rmax)) for i = 0:2)

                    for (i, geometry) in enumerate(geometries)
                        temp = false
                        pix = nothing
                        while !temp
                            pix = rand(cam.screen.pixels)
                            temp = coordinate_point(pix, geometry)[2] != 0
                        end
                        pixels[i] = pix
                    end

                    for n = 0:2
                        pix = pixels[n+1]
                        isindir = pix.screen_coordinate[2] > 0

                        ηcase1 = η(pix)
                        λcase1 = λ(pix)
                        roots = get_radial_roots(met, ηcase1, λcase1)
                        _, _, _, root = roots
                        τ1, _, _, _, _, issuccess = Krang.Gθ(pix, θs, isindir, n)
                        testθs, _, _, _, testn, _ = Krang.emission_inclination(pix, τ1)
                        @test testθs / θs ≈ 1 atol = 1e-5
                        @test testn == n
                    end
                end
            end
        end
    end
    @testset "Emission Coordinates" begin
        @testset "α:$α, β:$β, isindir:$isindir" for (α, β, isindir) in
                                                    [(10.0, 10.0, true), (1.0, -1.0, false)]
            θo = π / 4
            θs = π / 3
            a = 0.99
            met = Krang.Kerr(a)
            ηtemp = η(met, α, β, θo)
            λtemp = λ(met, α, θo)
            a2 = met.spin^2
            Δθ = (1.0 - (ηtemp + λtemp^2) / a2) / 2
            Δθ2 = Δθ^2
            desc = √(Δθ2 + ηtemp / a2)
            up = Δθ + desc
            θturning = acos(√up) * (1 + 1e-10)
            @testset "$pixtype" for (pixtype, pix) in [
                ("Intensity Pixel", Krang.IntensityPixel(met, α, β, θo)),
                (
                    "Cached Slow Light Intensity Pixel",
                    Krang.SlowLightIntensityPixel(met, α, β, θo),
                ),
            ]

                τ = Krang.Gθ(pix, θs, isindir, 0)[1]
                ts, testrs, ϕs, νr, νθ = Krang.emission_coordinates(pix, θs, isindir, 0)
                testrs2, ϕs2, νr2, νθ2 =
                    Krang.emission_coordinates_fast_light(pix, θs, isindir, 0)
                ts3, testrs3, testθs, ϕs3, νr3, νθ3 = Krang.emission_coordinates(pix, τ)
                testrs4, θs4, ϕs4, νr4, νθ4 = Krang.emission_coordinates_fast_light(pix, τ)

                testτ = Krang.Ir(pix, isindir, testrs)[1]
                @testset "Consistency between raytracing methods" begin
                    @test testrs / testrs2 ≈ 1.0 atol = 1e-5
                    @test ϕs2 / ϕs ≈ 1.0 atol = 1e-5
                    @test νr == νr2
                    @test νθ == νθ2
                    @test testrs / testrs3 ≈ 1.0 atol = 1e-5
                    @test ϕs / ϕs3 ≈ 1.0 atol = 1e-5
                    @test νr == νr3
                    @test νθ == νθ3
                    @test testrs / testrs4 ≈ 1.0 atol = 1e-5
                    @test θs4 / θs ≈ 1.0 atol = 1e-5
                    @test ϕs4 / ϕs ≈ 1.0 atol = 1e-5
                    @test νr == νr4
                    @test νθ == νθ4


                    @test testθs / θs ≈ 1.0 atol = 1e-5
                    @test testτ / τ ≈ 1.0 atol = 1e-5
                end

                fϕ(r, p) =
                    a *
                    (2r - a * λtemp) *
                    inv((r^2 - 2r + a^2) * √(r_potential(met, ηtemp, λtemp, r)))
                probϕ = IntegralProblem(fϕ, (testrs, Inf))
                solϕ = solve(probϕ, HCubatureJL(); reltol = 1e-8, abstol = 1e-8)
                Iϕ = solϕ.u

                gϕ(θ, p) = csc(θ)^2 * inv(√(Krang.θ_potential(met, ηtemp, λtemp, θ)))
                probϕs = IntegralProblem(gϕ, (θs, π / 2))
                solθs = solve(probϕs, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)
                probϕo = IntegralProblem(gϕ, (θo, π / 2))
                solθo = solve(probϕo, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)
                probϕ = IntegralProblem(gϕ, (θturning, π / 2))
                solθt = solve(probϕ, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)

                Gϕ = 0
                if isindir
                    if sign(cos(θs) * cos(θo)) > 0
                        Gϕ = abs(2solθt.u - (solθo.u + solθs.u))
                    else
                        Gϕ = abs(2solθt.u + solθs.u - solθo.u)
                    end
                else
                    if sign(cos(θs) * cos(θo)) > 0
                        Gϕ = abs(solθo.u - solθs.u)
                    else
                        Gϕ = abs(solθo.u + solθs.u)
                    end
                end

                @test (Iϕ + λtemp * Gϕ) / ϕs ≈ 1.0 atol = 1e-3

                ft(r, p) = (
                    (r^2 * (r^2 - 2r + a^2) + 2r * (r^2 + a^2 - a * λtemp)) *
                    inv((r^2 - 2r + a^2) * √(r_potential(met, ηtemp, λtemp, r)))
                )
                probt = IntegralProblem(ft, (testrs, 1e6))
                solt = solve(probt, HCubatureJL(); reltol = 1e-8, abstol = 1e-8)
                It = solt.u

                gt(θ, p) = cos(θ)^2 * inv(√(Krang.θ_potential(met, ηtemp, λtemp, θ)))
                probts = IntegralProblem(gt, (θs, π / 2))
                solθs = solve(probts, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)
                probto = IntegralProblem(gt, (θo, π / 2))
                solθo = solve(probto, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)
                probt = IntegralProblem(gt, (θturning, π / 2))
                solθt = solve(probt, HCubatureJL(); reltol = 1e-12, abstol = 1e-12)

                Gt = 0
                if isindir
                    if sign(cos(θs) * cos(θo)) > 0
                        Gt = abs(2solθt.u - (solθo.u + solθs.u))
                    else
                        Gt = abs(2solθt.u + solθs.u - solθo.u)
                    end
                else
                    if sign(cos(θs) * cos(θo)) > 0
                        Gt = abs(solθo.u - solθs.u)
                    else
                        Gt = abs(solθo.u + solθs.u)
                    end
                end

                @test ((It - 1e6 - 2log(1e6)) + a^2 * Gt) / ts ≈ 1.0 atol = 1e-3
            end
        end
    end

    @testset "on-axis (θ_o→0,π) geodesics" begin
        m = Kerr(0.5)
        pix(α, β, θd) = Krang.SlowLightIntensityPixel(m, α, β, deg2rad(θd))
        coords(p, f) = Krang.emission_coordinates(p, f * p.total_mino_time)  # → (t,r,θ,φ,νr,νθ,ok)
        # r,θ continuous across the pole (vortical central pixel, ρ<a)
        p0, plim = pix(0.106, 0.106, 0.0), pix(0.106, 0.106, 1e-3)
        _, r0, θ0, _, _, _, ok0 = coords(p0, 0.45)
        _, rl, θl, _, _, _, _ = coords(plim, 0.45)
        @test ok0
        @test isapprox(r0, rl; rtol = 1e-4)
        @test isapprox(θ0, θl; rtol = 1e-3)
        # angular half-orbit nonzero on-axis (rejection would return 0)
        @test Krang._absGθo_Gθhat(m, deg2rad(1e-6), Krang.η(m, 0.106, 0.106, deg2rad(1e-6)), Krang.λ(m, 0.106, deg2rad(1e-6)))[2] > 0
        # φ continuous across θo=0 (τ samples span a pole crossing)
        for f in (0.1, 0.45, 0.85)
            @test isapprox(coords(pix(5.0, 2.0, 0.0), f)[4], coords(pix(5.0, 2.0, 1e-4), f)[4]; atol = 2e-3)
        end
        # screen azimuth not collapsed
        @test !isapprox(coords(pix(5.0, 2.0, 0.0), 0.45)[4], coords(pix(2.0, 5.0, 0.0), 0.45)[4]; atol = 1e-6)
        # south-pole azimuth matches its limit
        @test isapprox(coords(pix(5.0, 2.0, 180.0), 0.45)[4], coords(pix(5.0, 2.0, 180.0 - 1e-4), 0.45)[4]; atol = 2e-3)
    end

    @testset "β=0 pixel equals its β→0± limit" begin
        # β=0: the observer sits at a θ turning point, both one-sided limits coincide
        coords(p, f) = Krang.emission_coordinates(p, f * p.total_mino_time)
        for (a, θod, α) in ((0.7, 20.0, 3.0), (0.7, 120.0, -4.0), (0.95, 60.0, 0.3), (-0.6, 160.0, 6.0), (0.5, 0.0, 3.0))
            pix(β) = Krang.SlowLightIntensityPixel(Kerr(a), α, β, deg2rad(θod))
            for f in (0.1, 0.45, 0.8)
                c0, cp, cm = coords(pix(0.0), f), coords(pix(1e-10), f), coords(pix(-1e-10), f)
                @test c0[7] && cp[7]
                @test collect(c0[1:4]) ≈ collect(cp[1:4]) rtol = 1e-7
                @test collect(c0[1:4]) ≈ collect(cm[1:4]) rtol = 1e-7
            end
            for θs in (π / 2, 1.2), n in 0:1, isindir in (true, false)
                e0, ep = Krang.emission_coordinates(pix(0.0), θs, isindir, n), Krang.emission_coordinates(pix(1e-10), θs, isindir, n)
                @test e0[6] == ep[6]
                e0[6] && @test collect(e0[1:3]) ≈ collect(ep[1:3]) rtol = 1e-7
            end
        end
    end

    @testset "α≈0 pixel (off-axis observer): pole-crossing azimuth" begin
        # λ = -α·sinθo → 0 geodesics cross the spin axis; φ must jump by π per crossing.
        # Degenerate at λ=0 (λ·Gϕ = 0·∞) and, pre-fix, numerically lost well before that
        # (1-up and the RJ p-argument cancel catastrophically).
        wrapφ(x) = mod(x + π, 2π) - π
        coords(p, f) = Krang.emission_coordinates(p, f * p.total_mino_time)
        # φ(α) continuous through α=0, F32 ≡ F64: compare against a trusted-α reference
        for T in (Float64, Float32), θod in (20.0, 60.0), β in (-5.0, 5.0)
            pref = Krang.SlowLightIntensityPixel(Kerr(0.9), 0.05, β, deg2rad(θod))
            for α in (0.0, 1e-6, 1e-4, 1e-3), f in (0.1, 0.35, 0.55, 0.8, 0.95)
                p = Krang.SlowLightIntensityPixel(Kerr(T(0.9)), T(α), T(β), T(deg2rad(θod)))
                c, cref = coords(p, T(f)), coords(pref, f)
                (c[7] && cref[7]) || continue
                min(c[3], π - c[3]) < 0.15 && continue  # skip the reference's own near-pole swing
                @test abs(wrapφ(Float64(c[4]) - cref[4])) < 0.1
            end
        end
        # φ jumps by ≈π across the first axis crossing (τ/τ_total: 0.305 → 0.318 spans it)
        for T in (Float64, Float32), α in (0.0, 1e-8, 1e-6)
            p = Krang.SlowLightIntensityPixel(Kerr(T(0.9)), T(α), T(-5.0), T(deg2rad(60)))
            Δφ = abs(wrapφ(Float64(coords(p, T(0.318))[4] - coords(p, T(0.305))[4])))
            @test 2.9 < Δφ < 3.4
        end
        # Carlson-form principal integrals ≡ Legendre-API F, Π, (F − E)/m (complete and incomplete)
        let n = 0.97, m = 0.97 / -3.2, JE = Krang.JacobiElliptic
            P = (p0 = 1 - n, p1 = n, ϕ_rf = 1.0, ϕ_rj = n / 3, t_rf = 0.0, t_rd = 1 / 3)
            @test collect(Krang._θ_principal(P, 1.0, 0.0, 1 - m, Krang.WithEmissionTime())) ≈
                  [JE.K(m), JE.Pi(n, m), (JE.K(m) - JE.E(m)) / m] rtol = 1e-12
            φ = asin(0.6)
            @test collect(Krang._θ_principal(P, 0.6, 1 - 0.6^2, 1 - m * 0.6^2, Krang.WithEmissionTime())) ≈
                  [JE.F(φ, m), JE.Pi(n, φ, m), (JE.F(φ, m) - JE.E(φ, m)) / m] rtol = 1e-12
        end
    end

    @testset "θ side vs the Mino-time θ ODE (vortical, turning points)" begin
        # Reference values: θ'' = Θ'(θ)/2 integrated with Vern9 (rtol 1e-13), θ'(0) = −β; Gϕ = ∫dτ/sin²θ, Gt = ∫cos²θ dτ.
        function θside(p, τ)
            c = Krang.emission_coordinates(p, τ)
            _, _, Gϕ, Gt, _ = Krang._θ_at(Krang.θ_motion(p), τ, Krang.WithEmissionTime())
            (c[3], Gϕ, Gt, c[6])
        end
        # vortical, mid inclination: before and after the equator-side turning point (τ ≈ 0.54);
        # pristine Krang took the second leg as indirect (Gϕ off by 0.2, νθ flipped)
        p = Krang.SlowLightIntensityPixel(Kerr(0.99), -0.27225, -0.225, 0.8)
        for (τ, θ, Gϕ, Gt, νθ) in [(0.3, 0.8485130612335592, 0.5539109713848771, 0.13740920813112042, false),
                                    (0.62, 0.858009384957387, 1.1140895421045862, 0.27460473143906183, true),
                                    (0.7, 0.8535467677551235, 1.2543493310545086, 0.308974887932156, true)]
            r = θside(p, τ)
            @test collect(r[1:3]) ≈ [θ, Gϕ, Gt] rtol = 1e-11
            @test r[4] == νθ
            # mirror geodesic (α, −β, π − θo): θ ↦ π − θ, same Gϕ and Gt, opposite νθ
            rm = θside(Krang.SlowLightIntensityPixel(Kerr(0.99), -0.27225, 0.225, π - 0.8), τ)
            @test collect(rm[1:3]) ≈ [π - θ, Gϕ, Gt] rtol = 1e-11
            @test rm[4] == !νθ
        end
        # θs-driven API: both in-cone crossings of θs = 0.858 are labelled (pristine: only the first)
        τs = sort([Krang.Gθ(p, 0.858, isindir, n)[1] for n in 0:3, isindir in (true, false) if Krang.Gθ(p, 0.858, isindir, n)[end]])
        @test τs[1:2] ≈ [0.4386742835398669, 0.6202422123581879] rtol = 1e-10
        @test all(>(p.total_mino_time), τs[3:end])
        # every label round-trips through emission_inclination
        for n in 0:3, isindir in (true, false)
            τ, _, _, _, _, ok = Krang.Gθ(p, 0.858, isindir, n)
            ok || continue
            @test Krang.emission_inclination(p, τ)[5:6] == (n, isindir)
        end
        # θs-API νθ: emission_radius / fast_light / emission_coordinates agree (pristine: out of the cone the first two
        # dropped the θs > π/2 flip)
        for (α, β, θo) in ((3.0, 2.0, π / 4), (3.0, -2.0, 3π / 4), (-0.27225, -0.225, 0.8)), θs in (0.3, 0.83, 1.2, 2.0, 2.9),
            n in 0:2, isindir in (true, false)
            q = Krang.SlowLightIntensityPixel(Kerr(0.99), α, β, θo)
            ec = Krang.emission_coordinates(q, θs, isindir, n)
            ec[end] || continue
            @test Krang.emission_radius(q, θs, isindir, n)[3] == ec[5]
            @test Krang.emission_coordinates_fast_light(q, θs, isindir, n)[4] == ec[5]
        end
        # vortical observer exactly at a turning point (β = 0): τo must not lose √eps to argo ≈ 1
        p0 = Krang.SlowLightIntensityPixel(Kerr(0.7), -1 / 3, 0.0, deg2rad(20))
        for (τ, θ, Gϕ, Gt) in [(0.16750803915778673, 0.35112484236322433, 1.4265777066727954, 0.14783910615201648),
                                (0.390852091368169, 0.3599388903289363, 3.275559367431805, 0.3441996136434007)]
            @test collect(θside(p0, τ)[1:3]) ≈ [θ, Gϕ, Gt] rtol = 1e-11
        end
        # ... and at β = 1e-9 (uo − u₋ ∝ β² from (u₊ − uo)(uo − u₋) = β²sin²θo/a², not from the cancelling difference)
        p0 = Krang.SlowLightIntensityPixel(Kerr(0.7), -0.2, 1e-9, deg2rad(20))
        for (τ, θ, Gϕ, Gt) in [(0.16695570128530912, 0.3484047040711996, 1.4289763446669208, 0.14744926292874563),
                                (0.3895633029990546, 0.3455154971510811, 3.3522394418025083, 0.3442906491954231)]
            @test collect(θside(p0, τ)[1:3]) ≈ [θ, Gϕ, Gt] rtol = 1e-11
        end
    end

    @testset "Float32 finiteness on near-singular captured rays" begin
        # Captured rays whose t/φ elliptic integrals (Ip/Im) sit on a Π-pole overflow to ±Inf
        # in Float32 at a razor-thin τ, while Float64 stays finite. Case-4 hits it via f2/S1,
        # case-3 via _R1_alpha_combined's f1_α. Public-API reproducers.
        reprs = [
            (0.9f0, -0.35225052f0, 0.039138954f0, 0.29670566f0, 0.265696f0),          # case-4 (f2)
            (0.9f0, -2.5551102f0, -0.35618728f0, Float32(deg2rad(17)),
                let p = Krang.SlowLightIntensityPixel(Kerr(0.9f0), -2.5551102f0, -0.35618728f0, Float32(deg2rad(17)))
                    τt = Krang.total_mino_time(p); Δτ = (0.01f0 - 0.99f0) * τt / 800
                    (0.99f0 * τt + Δτ / 2) + 442 * Δτ                                  # case-3 (f1_α)
                end),
        ]
        @testset "α=$α β=$β" for (a, α, β, θo, τ) in reprs
            c32 = Krang.emission_coordinates(Krang.SlowLightIntensityPixel(Kerr(a), α, β, θo), τ)
            c64 = Krang.emission_coordinates(
                Krang.SlowLightIntensityPixel(Kerr(Float64(a)), Float64(α), Float64(β), Float64(θo)), Float64(τ))
            @test all(isfinite, c32[1:4])        # the fix: no ±Inf overflow (was the bug)
            @test c32[2] ≈ c64[2] rtol = 1e-2    # r is well-conditioned and matches Float64
            # t/φ (the coords that overflowed) are finite but, at this exact razor-thin singular
            # τ, intrinsically Float32-imprecise (~30% vs Float64); finiteness is the guard.
        end
    end

    @testset "Float32 acos domain (near-critical ray to the pole)" begin
        # cosθ of this photon-ring ray reaching θ≈π is in [-1,1] mathematically but rounds just past −1 in Float32
        α, β, θo, τ = -0.005088f0, -5.452478f0, 0.296706f0, 0.525125f0
        c32 = Krang.emission_coordinates(Krang.SlowLightIntensityPixel(Kerr(0.9f0), α, β, θo), τ)
        c64 = Krang.emission_coordinates(
            Krang.SlowLightIntensityPixel(Kerr(0.9), Float64(α), Float64(β), Float64(θo)), Float64(τ))
        @test all(isfinite, (c32[2], c32[3]))
        @test c32[3] ≈ c64[3] atol = 1e-3
    end
end
