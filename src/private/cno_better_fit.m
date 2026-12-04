function yes = cno_better_fit(x, residual, previous, previousResidual, tolerance)
%CNO_BETTER_FIT Compare support size only among feasible candidates.
% In unit-measurement coordinates, differences of a few ulps in the
% residual give little information about competing exact reconstructions.
feasible = residual <= tolerance;
previousFeasible = previousResidual <= tolerance;
if ~isfinite(residual)
    yes = false;
elseif feasible ~= previousFeasible || ~isfinite(previousResidual)
    yes = feasible || residual < previousResidual;
elseif feasible && nnz(x) ~= nnz(previous)
    yes = nnz(x) < nnz(previous);
elseif abs(residual - previousResidual) > 32 * eps(max(1, previousResidual))
    yes = residual < previousResidual;
elseif nnz(x) ~= nnz(previous)
    yes = nnz(x) < nnz(previous);
else
    yes = norm(x, 1) < norm(previous, 1);
end
end
