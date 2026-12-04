function [best, method, rounds] = cno_refine(A, b, tolerance, geometry, best, method, options)
%CNO_REFINE Search other supports using power-mean reweighting and a swarm.
% Q has orthonormal rows. Alternate support proposals from the weighted L1
% PNN (Eq. 14) and the positive-weight quadratic KKT system (Eqs. 16-20).
% Check each proposed support against the original measurement-space bound.
Q = geometry.A;
y = geometry.b;
[r, n] = size(Q);
q = Q' * y;
step = norm(q, inf);
rounds = 0;
if step == 0
    return
end

count = options.numModels;
positions = repmat(q, 1, count);
if count > 1
    positions(:,2) = best;
end
if count > 2
    positions(:,3:end) = positions(:,3:end) + ...
        (norm(q) / sqrt(n)) * randn(n, count-2);
end
velocity = zeros(n, count);
personal = positions;
personalResidual = inf(1, count);
residual = norm(A*best - b);
stall = 0;
while true
    rounds = rounds + 1;
    oldSize = nnz(best);
    oldFeasible = residual <= tolerance;
    for i = 1:count
        anchor = positions(:,i);
        state = anchor;
        agreed = false;
        p = options.exponentRange(1) + diff(options.exponentRange) * rand;
        decay = options.decayRange(1) + diff(options.decayRange) * rand;
        for mm = 1:4
            % The common factor in Eqs. 12 and 16 cancels. Smoothing lets
            % a coordinate re-enter the support and bounds the weight ratio.
            magnitude = abs(anchor);
            delta = max(0.04 * max(magnitude) * 0.5^(mm-1), eps(step));
            typical = max(median(magnitude), delta);
            logWeight = (p - 1) * log((magnitude + delta) / typical);
            if mod(mm,2) == 0
                % W_ii is proportional to |anchor_i|^(2*(p-1)).
                % Solve min ||sqrt(W)*x|| with Q*x=y via thin QR of
                % W^(-1/2)*Q'. Positive weights make the KKT primal unique.
                inverseRoot = exp(min(log(100), max(-log(100), -logWeight)));
                [Z,R] = qr(bsxfun(@times, inverseRoot, Q'), 0);
                anchor = inverseRoot .* (Z * (R' \ y));
                state = anchor;
                source = 'power-mean KKT';
            else
                weights = exp(min(log(100), max(-log(100), logWeight)));
                if rounds == 1 && i == 1 && mm == 1
                    weights(:) = 1;
                end
                [anchor, state] = projected_l1(Q, q, state, step * weights);
                source = 'power-mean PNN';
            end
            % Projecting once gives a ranking even before the inner solve
            % has converged. Test no more atoms than the feasible incumbent.
            ranked = anchor + Q' * (y - Q*anchor);
            [~, order] = sort(abs(ranked), 'descend');
            limit = r;
            if residual <= tolerance
                limit = min(limit, nnz(best));
            end
            support = order(1:limit);
            [trial, fit] = cno_prefix_fit(A, b, tolerance, support);
            if cno_better_fit(trial, fit, personal(:,i), personalResidual(i), tolerance)
                personal(:,i) = trial;
                personalResidual(i) = fit;
            end
            previous = best;
            if cno_better_fit(trial, fit, best, residual, tolerance)
                best = trial;
                residual = fit;
                method = source;
            end
            % Independent L1 and pursuit estimates agreeing on a sparse,
            % feasible support provide an inexpensive stopping heuristic.
            if rounds == 1 && i == 1 && mm == 1 && fit <= tolerance && ...
                    nnz(trial) < r/2 && isequal(find(trial),find(previous))
                agreed = true;
            elseif agreed
                return
            end
            p = max(-32, p * decay);
        end
        positions(:,i) = anchor;
    end
    if (residual <= tolerance && ~oldFeasible) || (oldFeasible && nnz(best) < oldSize)
        stall = 0;
    else
        stall = stall + 1;
    end
    if stall >= max(1, options.stallIterations)
        return
    end
    velocity = 0.5 * velocity + rand(n,count) .* (personal - positions) + ...
        rand(n,count) .* bsxfun(@minus, best, positions);
    positions = positions + velocity;
end
end

function [signal, state] = projected_l1(Q, q, state, weights)
% Unit-step update (Eq. 29). Q'*(Q*v) applies the projector without
% allocating an n-by-n matrix. The bounded solve supplies support proposals.
for iteration = 1:80
    clipped = min(weights, max(-weights, state));
    signal = state - clipped;
    change = q - Q' * (Q * (signal - clipped)) - clipped;
    state = state + change;
    if norm(change) <= 1e-6 * norm(q)
        break
    end
end
signal = state - min(weights, max(-weights, state));
end
