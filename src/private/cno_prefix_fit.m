function [x, residual] = cno_prefix_fit(A, b, tolerance, support, coefficients)
%CNO_PREFIX_FIT Refit the shortest feasible prefix of an ordered support.
% Feasible prefixes remain feasible as columns are added. This ordering is
% supplied by the search method, not by the least-squares coefficients.
if nargin < 5
    % Rankings from the swarm can select repeated atoms. Keep a maximal
    % independent subset, restoring the proposed order for prefix tests.
    [Q,R,pivot] = qr(full(A(:,support)), 0);
    d = abs(diag(R));
    k = sum(d > size(A,1) * eps(max(d)));
    [indices, order] = sort(pivot(1:k));
    support = support(indices);
    values = R(1:k,1:k) \ (Q(:,1:k)' * b);
    coefficients = values(order);
end
x = zeros(size(A,2), 1);
x(support) = coefficients;
residual = norm(A(:,support)*coefficients - b);
if ~isfinite(residual) || residual > tolerance
    return
end
low = 1;
high = numel(support);
while low < high
    mid = floor((low + high) / 2);
    indices = support(1:mid);
    values = A(:,indices) \ b;
    fit = norm(A(:,indices)*values - b);
    if fit <= tolerance
        high = mid;
        x(:) = 0;
        x(indices) = values;
        residual = fit;
    else
        low = mid + 1;
    end
end
end
