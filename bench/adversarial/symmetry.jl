# Manual experiments on E_b(h) = (h'h - b)^2/4. The oracle vectors are
# analytic. No model or measurement receives them as inputs.
function symmetry_cases()
    [
        fixture(:F27, (radii=(.5, 1., 2.), offsets=(-.1, -.05, .05, .1)),
                (:samples, :max_distance_over_bound, :violations, :false_minima,
                 :quartic_residual_order), [12, 1/(.9*1.9), 0, 0, 3]),
        fixture(:F28, (tilt=.462, separation=2π/3, shells=(0., .5, 1., 1.5, 2.)),
                (:radial_error, :haar_error, :angular_range, :gradient_error,
                 :hessian_error, :minimum_hausdorff, :radius_error),
                [0, 0, .462, .231, 0, 2.1, .1]),
        fixture(:F29, (b=(1., .25, .02, .01, 0., -.01), shift=.02, tube=.1),
                (:certified, :bound_violations, :max_certified_shift, :collapsed,
                 :zero_gap, :max_radius_error), [2, 0, .5-sqrt(.23), 2, 1, 0]),
        fixture(:L28, (b=1., sensors=(0., .5, 1., 1.25)),
                (:inside, :tangent, :outside, :max_branches_lost, :kernel_inside,
                 :kernel_tangent, :stale_generators, :hidden_breaks, :restored_kernel),
                [2, 1, 0, 2, 0, 1, 4, 1, 1]),
        fixture(:L29, (b=(.25, 1., 4.), angles=(0., π/3, π/2), speed=2.,
                       step=1e-5, damping=.5),
                (:bordered_error, :normal_error, :pinv_error, :fixed_fd_error,
                 :moving_fd_error, :max_damping_bias, :coordinate_disagreement,
                 :adjoint_bound_excess), [0, 0, 0, 0, 0, .5, 4, 0]),
        fixture(:L30, (steps=(.01, .001, .0001),),
                (:left, :right, :square_left, :square_right, :positive_gap,
                 :negative_gap, :gap_at_zero, :false_smooth, :square_smooth),
                [0, 1, 0, .0001, .0002, .0001, 0, 0, 1])
    ]
end

direction(t) = [cos(t), sin(t)]
circle_gradient(h, b) = (dot(h,h) - b) * h
circle_hessian(h, b) = 2h*h' + (dot(h,h) - b)*I

function tube_test(d, naive)
    ratios = Float64[]
    for r in d.radii, offset in d.offsets
        h = [r*(1+offset), 0.]
        # In this tube the Hessian is 6*1.1r-Lipschitz and the gap is 2r².
        distance = abs(norm(h)-r)
        gap = 2r^2
        6*1.1r*distance <= gap || error("offset outside certified tube")
        bound = 2norm(circle_gradient(h, r^2))/gap
        push!(ratios, distance/bound)
    end
    # Both the circle centre and a saddle with a flat tangent are stationary.
    stationary = (circle_hessian(zeros(2), 1.), Diagonal([0., 2., -2.]))
    false_minima = count(H -> naive || eigmin(H) >= 0, stationary)
    residual(x) = norm(circle_gradient([x, 0.], 0.))
    [length(ratios), maximum(ratios), count(>(1),ratios), false_minima,
     log2(residual(.5)/residual(.25))]
end

# Minimise c₀ + c₁r² + c₂r⁴ - a*r for r≥0. For a>0 there is one
# positive crossing of the derivative. At a=0 include a possible minimum at 0.
function radial_minimum(c, a)
    c[3] > 0 && a >= 0 || throw(ArgumentError("expected confining quartic"))
    slope(r) = 2c[2]*r + 4c[3]*r^3 - a
    lo, hi = 0., 1.
    while slope(hi) <= 0
        hi *= 2
    end
    for _ in 1:80
        mid = (lo+hi)/2
        if slope(mid) < 0
            lo = mid
        else
            hi = mid
        end
    end
    (lo+hi)/2
end

function averaging_test(d, rng, naive)
    # Fit the same tilted training observations with radial features and with
    # two additional linear features. The four directions cancel linear terms.
    points = [r*direction(t) for r in d.shells for t in (0., π/2, π, 3π/2)]
    s = [dot(x,x) for x in points]
    X = [ones(length(s)) s s.^2]
    targets = (s .- 1).^2 / 4 + d.tilt * first.(points)
    radial = X \ targets
    full = [X first.(points) last.(points)] \ targets
    # Haar integration of this basis drops the two linear coefficients.
    haar = full[1:3]
    phase = 2π*rand(rng)
    rotate(t) = [cos(t) -sin(t); sin(t) cos(t)]
    # A randomly rotated pair with fixed separation has reproducible amplitude.
    tilt = (rotate(phase)' + rotate(phase+d.separation)') * full[4:5] / 2
    a = norm(tilt)
    a > 1e-12 || error("expected a symmetry-breaking sample")
    axis = tilt/a
    energy(c,h) = c[1] + c[2]*dot(h,h) + c[3]*dot(h,h)^2
    sampled(h) = energy(haar,h) + dot(tilt,h)
    clean(h) = (dot(h,h)-1)^2/4
    probes = [direction(phase + k*π/4)*r for k in 0:7 for r in (.3, 1., 1.2)]
    fit_error(c) = maximum(h -> abs(energy(c,h)-clean(h)), probes)
    grad(h) = (2haar[2]+4haar[3]*dot(h,h))*h + tilt
    hess(h) = (2haar[2]+4haar[3]*dot(h,h))*I + 8haar[3]*h*h'
    radius = radial_minimum(haar, a)
    # The entire minimiser set is now one point opposite the tilt. Ignoring
    # the missing angles and comparing radii alone is the negative control.
    hausdorff = naive ? abs(radius-1) : norm(-radius*axis-axis)
    [fit_error(radial), fit_error(haar), sampled(axis)-sampled(-axis),
     maximum(h -> norm(grad(h)-circle_gradient(h,1.)), probes),
     maximum(h -> opnorm(hess(h)-circle_hessian(h,1.)), probes),
     hausdorff, abs(radius-1)]
end

function collapse_test(d, naive)
    certified = violations = collapsed = zero_gap = 0
    worst = radius_error = 0.
    for b in d.b
        r = sqrt(max(b,0.))
        observed = radial_minimum((b^2/4, (d.shift-b)/2, .25), 0.)
        radius_error = max(radius_error, abs(observed-sqrt(max(b-d.shift,0.))))
        collapsed += r > 0 && observed < 1e-10
        zero_gap += norm(circle_hessian([r,0.], b)) == 0
        # Minimum true radial curvature on [r-w,r+w]. The perturbation is
        # shift*||h||²/2, with gradient error at most |shift|*(r+w).
        w = r*d.tube
        mu = 3(r-w)^2-b
        delta = abs(d.shift)*(r+w)
        if r > 0 && (naive || (mu > 0 && delta < mu*w && abs(d.shift) <= mu/2))
            certified += 1
            worst = max(worst, abs(observed-r))
            violations += abs(observed-r) > delta/mu + 1e-12
        end
    end
    [certified, violations, worst, collapsed, zero_gap, radius_error]
end

function sensor_test(d, naive)
    r = sqrt(d.b)
    old = [r,0.]  # representative cached on the positive horizontal axis
    sensor = [1.,0.]
    counts, nullities = Int[], Int[]
    lost = stale = hidden = 0
    for c in d.sensors
        y2 = d.b-c^2
        ys = y2 < 0 ? () : y2 == 0 ? (0.,) : (sqrt(y2), -sqrt(y2))
        points = [[c,y] for y in ys]
        cached_count = Int(old[1] == c)
        push!(counts, naive ? cached_count : length(points))
        lost = max(lost, length(points)-cached_count)
        for h in points
            H = circle_hessian(h,d.b) + sensor*sensor'
            tangent = [-h[2],h[1]]/r
            push!(nullities, 2-rank(H; atol=1e-10))
            broken = norm(H*tangent) > 1e-10
            stale += broken
            # At tangency the old tangent passes the linear test but a finite rotation
            # violates the sensor. A quarter turn must also preserve the sensor if this is a symmetry.
            hidden += !broken && abs(-h[2]-c) > 1e-10
        end
    end
    # Delete the sensor from the factor list at a solution where it removed the
    # tangent. The kernel must come back. The control leaves the deleted factor in.
    inside = [c for c in d.sensors if c^2 < d.b]
    isempty(inside) && throw(ArgumentError("L28 needs a sensor strictly inside the circle"))
    c = argmin(abs, inside)  # farthest from tangency, where the rank test is clearest
    h = [c, sqrt(d.b-c^2)]
    circle_factor(h) = circle_hessian(h,d.b)
    sensor_factor(_) = sensor*sensor'
    nullity(factors) = 2-rank(sum(f(h) for f in factors); atol=1e-10)
    nullity([circle_factor, sensor_factor]) == 0 ||
        throw(ArgumentError("L28 needs a sensor farther from tangency: the rank is unresolved at 1e-10"))
    restored = nullity(naive ? [circle_factor, sensor_factor] : [circle_factor])
    [first(counts), counts[end-1], last(counts), lost, first(nullities),
     last(nullities), stale, hidden, restored]
end

function adjoint_test(d, naive)
    worst = zeros(8)
    for b in d.b, angle in d.angles
        n = direction(angle)
        t = [-n[2],n[1]]
        h = sqrt(b)*n
        H = circle_hessian(h,b)
        rhs = 2h
        # B=-h. The sign of the chain rule therefore gives +h'w.
        w = ([H t; t' 0.] \ [rhs; 0.])[1:2]
        normal = n*(dot(n,rhs)/dot(n,H*n))
        pseudo = pinv(H; atol=1e-12)*rhs
        damped = (H+d.damping*I) \ rhs
        lift(x,speed) = sqrt(x)*direction(angle+speed*(x-b))
        fd(f,speed) = (f(lift(b+d.step,speed))-f(lift(b-d.step,speed)))/(2d.step)
        square(x) = dot(x,x)
        # A nonzero normal residual and an arbitrary tangent error exercise
        # the bound even when the direct linear solve is essentially exact.
        trial = w + .01n + .3t
        residual = H*trial-rhs
        bound = norm(h)*norm(residual-t*dot(t,residual))/(2b)
        measurements = [abs(dot(h, naive ? damped : w)-1),
                        abs(dot(h,normal)-1), abs(dot(h,pseudo)-1),
                        abs(fd(square,0.)-1), abs(fd(square,d.speed)-1),
                        abs(dot(h,damped)-1), abs(fd(first,d.speed)-fd(first,0.)),
                        max(0.,abs(dot(h,trial-w))-bound)]
        worst = max.(worst,measurements)
    end
    worst
end

function transition_test(d, naive)
    radius(b) = radial_minimum((b^2/4, -b/2, .25), 0.)
    function gap(b)
        H = circle_hessian([radius(b),0.], b)
        # Only the radial direction is normal on a positive-radius orbit.
        b > 0 ? H[1,1] : eigmin(Symmetric(H))
    end
    value(b,k) = radius(b)^(2k)
    slopes(s,k) = ((value(0.,k)-value(-s,k))/s, (value(s,k)-value(0.,k))/s)
    # First-order one-sided differences. The squared readout's jump estimate
    # shrinks with step size. The kink's stays constant.
    jumps(k) = [abs(right-left) for s in d.steps for (left,right) in (slopes(s,k),)]
    function smooth(k)
        # The control mistakes a finite pseudoinverse result at zero for
        # evidence of differentiability, without comparing either side.
        if naive
            h = zeros(2)
            derivative = dot(h,pinv(circle_hessian(h,0.))*(2k*dot(h,h)^(k-1)*h))
            return isfinite(derivative)
        end
        differences = jumps(k)
        last(differences) < first(differences)/2
    end
    s = last(d.steps)
    [slopes(s,1)..., slopes(s,2)..., gap(s), gap(-s), gap(0.), Int(smooth(1)), Int(smooth(2))]
end

function symmetry_measurement(id,d,rng; naive=false)
    id == :F27 && return tube_test(d,naive)
    id == :F28 && return averaging_test(d,rng,naive)
    id == :F29 && return collapse_test(d,naive)
    id == :L28 && return sensor_test(d,naive)
    id == :L29 && return adjoint_test(d,naive)
    id == :L30 && return transition_test(d,naive)
    nothing
end
