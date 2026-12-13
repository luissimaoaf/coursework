function [T,c] = GS(A,B)
%   Jacobi - Returns the Gauss-Sidel matrix M and c vector for the
%            Gauss-Sidel iteration method


%%   Test input
if ~ismatrix(A) || size(A,1) ~= size(A,2)
   error('Gauss-Sidel: A is not a square matrix.')
end

if ~isequal(size(B), [size(A,2) 1])
    error('Gauss-Sidel: Vector B does not have the correct size.');
end

%% Algorithm

D= diag(diag(A));
U= -triu(A,1);
L= -tril(A,-1);

DLinv= inv(D-L);
T= DLinv*U;
c=DLinv*B;

end